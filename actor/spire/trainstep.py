"""Fast PPO micro-steps on CUDA for :class:`spire.learner.Learner` (py-stage2-2).

Why: the eager learner is CPU-bound on this machine (one core busy, GPU ~60% busy, 32k samples/s on real
frames) and synchronises with the device several times per micro-batch (non-pinned host->device copies,
``isfinite(loss)``, the minibatch denominators, the grad-norm read). Under WDDM the GPU is time-sliced
between processes, so every synchronisation waits for a slice of the actor's context: next to one actor
process the eager learner fell to ~11k samples/s. Here every micro-batch is

1. collated by the C kernel ``collate_idx`` straight from the iteration's concatenated sample block into a
   recycled pinned staging buffer (no GIL; ~9x faster than ``Tokenizer.collate``), together with the
   per-sample training columns (:data:`PF_COLS`);
2. copied to a static device buffer with ONE asynchronous host->device copy;
3. run as forward + PPO loss + backward + diagnostics accumulation - either eagerly (``graphs=False``) or by
   replaying a CUDA graph captured once per padded micro-batch shape (``graphs=True``), which removes the
   per-op Python / launch cost (a few hundred kernels per micro-batch).

The minibatch denominators live in a device tensor written by an asynchronous copy, gradients accumulate
into persistent ``.grad`` buffers (never set to None in this mode: the graphs hold their addresses), the
optimiser step skips non-finite minibatches on the device (fused AdamW ``found_inf``) and the diagnostics
are device sums read once per update - so the CPU queues a whole minibatch ahead of the GPU and never
waits for it.

Micro-batches here are strictly per token bucket (padded to their bucket, at most
``min(micro_batch, micro_tokens // bucket)`` samples) and padded with empty samples to a small set of batch
sizes (the bucket's cap, or a power of two >= 8 for the last partial chunk); the other dimensions are rounded
up and only ever grow per (batch, tokens), so a run captures a few dozen graphs in its first iterations and
none after that. Padded samples have ``valid = 0`` and contribute nothing. The loss is the one of
:meth:`spire.learner.Learner._minibatch` term for term.
"""
from __future__ import annotations

import dataclasses
import os
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .distributions import (batch_choice_keys, batch_potion_mask, choice_uniform_probs, exploration_table,
                            kind_coefficients, legal_uniform_log_probs, potion_mix_log_probs, uniform_cross_entropy)
from .kickstart import distil_sums, kick_loss, smooth_table
from .critic import empty_crit
from .model import CAPTURE_LOCK, SpireNet, capture_graph, hl_gauss_probs, packed_layout, packed_views

# RL_ASYNC_COMPILE=1 (with RL_DELAY_CAPTURE=1): compiles of recurring shapes run in one background thread per
# process, never on the training critical path; shapes below the reuse threshold stay eager for good
# Warm-standby only: seal the per-device graph pool before loading live weights.
_STATIC_POOL = os.getenv("RL_STATIC_POOL") == "1" and bool(os.getenv("RL_STANDBY_DIR"))
_ASYNC_COMPILE = not _STATIC_POOL and os.environ.get("RL_ASYNC_COMPILE", "0") == "1"
_MIN_USES = int(os.environ.get("RL_CAPTURE_MIN_USES", "3"))
_MIN_USES_BIG = int(os.environ.get("RL_CAPTURE_MIN_USES_BIG", "12"))
_BG: dict[str, Any] = {}
if _ASYNC_COMPILE:
    import torch._functorch.config as _fc
    if hasattr(_fc, "force_non_lazy_backward_lowering"):
        _fc.force_non_lazy_backward_lowering = True


def _bg_pool() -> Any:
    if "pool" not in _BG:
        from concurrent.futures import ThreadPoolExecutor
        _BG["pool"] = ThreadPoolExecutor(1, thread_name_prefix="lp-compile")
    return _BG["pool"]


def _bg_stream(device: torch.device) -> Any:
    k = f"s{device}"
    if k not in _BG:
        _BG[k] = torch.cuda.Stream(device)
    return _BG[k]
from .rules import teach_loss
from .schema import ActionCol
from .taste import taste_log_prob
from .temperature import tempered_log_probs
from .tokenize import BatchShape, Ent, SampleBlock, Tokenizer
from .jointseat import joint_matrix, local_groups
from . import featrows, frontpack, lpprof, mfu

if TYPE_CHECKING:
    from .learner import PPOConfig, _Accum

PF_COLS = ("logp_b", "adv", "ret", "v_old", "pol", "ent_coef", "log_legal", "win", "win_mask", "floors", "hp",
           "hp_mask", "valid", "logp_ref", "t_keep", "t_add", "beh_temp", "combat", "pot_eps", "val_w",
           "g0", "g1", "g2", "g3")
"""Per-sample float32 training columns of a micro-batch (``valid`` = 1 for real samples, 0 for padding;
``t_keep`` / ``t_add``: the :mod:`spire.taste` terms, read only when taste is on; ``beh_temp`` / ``combat``: the
:mod:`spire.temperature` behaviour temperature of the step (read only in a tempered iteration) and its combat flag;
``pot_eps``: combat potion exploration weight, read only when ``cfg.potion_exploration > 0``;
``val_w``: per-row value-loss IPW weight, read only when ``ipw_value`` is True)."""
(C_LOGP, C_ADV, C_RET, C_VOLD, C_POL, C_ENT, C_LOGL, C_WIN, C_WINM, C_FLO, C_HP, C_HPM, C_VALID,
 C_REF, C_TKEEP, C_TADD, C_BTEMP, C_COMBAT, C_POTEPS, C_VALW) = range(20)
C_G0 = 20  # spire.jointseat: g0..g3 = the decision's rows (global row + 1 in the learner, micro position + 1 here)
NF = len(PF_COLS)
CRITIC_PF_COLS = ("ret_win", "ret_prog", "ret_surv")
"""The critic's columns, after :data:`PF_COLS` in a critic learner only (the fight-head
columns of the contract are out of v1): the tower's targets RET_WIN (in [0, 1]), RET_PROG, RET_SURV."""
C_RWIN, C_RPROG, C_RSURV = range(NF, NF + len(CRITIC_PF_COLS))
NF_CRITIC = NF + len(CRITIC_PF_COLS)
DEN_COLS = ("pol", "win", "floors", "hp", "all", "v_scale", "epoch0", "val_w")
"""Minibatch-level scalars of the loss: denominators, the value-loss scale, the epoch-0 flag and IPW value weight sum."""
(D_POL, D_WIN, D_FLO, D_HP, D_ALL, D_VSCALE, D_E0, D_VALW) = range(len(DEN_COLS))
_ALIGN = 64


def round_dim(n: int, lo: int) -> int:
    """Padded size of a dimension: a power of two up to 1024, then the next multiple of 1/8 of the power of
    two above (<= 12.5% padding; few distinct sizes)."""
    n = max(n, lo)
    p = 1 << max(0, n - 1).bit_length()
    if p <= 1024:
        return p
    q = p // 8
    return -(-n // q) * q


def batch_cap(cfg: "PPOConfig", bucket: int) -> int:
    """Samples per micro-batch of token bucket ``bucket`` (the eager learner's micro_batch / micro_tokens)."""
    cap = cfg.micro_batch
    if cfg.micro_tokens is not None:
        cap = min(cap, max(1, cfg.micro_tokens // max(1, bucket)))
    return max(1, cap)


def bucket_micros(mb: np.ndarray, buckets: np.ndarray, cfg: "PPOConfig") -> list[tuple[int, np.ndarray]]:
    """Micro-batches of minibatch ``mb`` (sample indices): per token bucket (largest first, minibatch order
    inside a bucket), the bucket's samples split into the fewest chunks of at most :func:`batch_cap` samples,
    of equal size (so the padding to :func:`pad_batch` stays small). Returns ``(bucket, indices)`` pairs."""
    b = buckets[mb]
    order = np.argsort(-b, kind="stable")
    idx, bs = mb[order], b[order]
    out: list[tuple[int, np.ndarray]] = []
    if not len(idx):
        return out
    cuts = np.flatnonzero(np.diff(bs)) + 1
    for lo, hi in zip(np.r_[0, cuts].tolist(), np.r_[cuts, len(idx)].tolist()):
        t = int(bs[lo])
        k = -(-(hi - lo) // batch_cap(cfg, t))
        out.extend((t, part) for part in np.array_split(idx[lo:hi], k))
    return out


_LP_BPAD = int(os.environ.get("RL_LP_BPAD", "0") or 0)  # small batches padded to a multiple of this (0 = off)
_LP_HEADROOM = float(os.environ.get("RL_LP_HEADROOM", "0") or 0)  # shape headroom factor (0 = default)


def _lp_inductor_opts() -> dict[str, Any]:
    """``RL_LP_CORE_OPTS="triton.persistent_reductions=0+max_fusion_size=32"``: torch.compile inductor options
    of the learner's compiled core (another inductor cache key: a cold compile)."""
    out: dict[str, Any] = {}
    for kv in os.environ.get("RL_LP_CORE_OPTS", "").split("+"):
        if "=" not in kv:
            continue
        k, v = kv.split("=", 1)
        val: Any = v
        if v.lower() in ("true", "false"):
            val = v.lower() == "true"
        else:
            try:
                val = int(v)
            except ValueError:
                try:
                    val = float(v)
                except ValueError:
                    pass
        if k.strip() == "triton.persistent_reductions":
            val = bool(val)
        out[k.strip()] = val
    return out


def pad_batch(b: int, cap: int) -> int:
    """Padded batch size of a micro-batch of ``b`` samples: 8 for small ones, else the next multiple of the
    largest power of two <= b / 8 (< 12.5% padding; 8-16 sizes per octave). ``cap`` (the bucket's micro-batch
    cap) is accepted for the caller's bookkeeping; chunks never exceed it. ``RL_LP_BPAD=m``: also at least the
    next multiple of m (fewer distinct small batch sizes, so fewer graph shapes / captures; padded samples are
    ``valid = 0``)."""
    if _STATIC_POOL:
        q = max(8, 1 << max(0, b.bit_length() - 3))
        return max(8, min(max(b, cap), -(-b // q) * q))
    del cap
    if b <= 8:
        p = 8
    else:
        q = 1 << max(0, (b // 8).bit_length() - 1)
        p = -(-b // q) * q
    if _LP_BPAD > 0:
        p = max(p, -(-b // _LP_BPAD) * _LP_BPAD)
    return p


@dataclass(eq=False)
class _Stage:
    """Pinned host staging of one micro-batch of a shape (packed batch | per-sample floats | ints)."""

    buf: Tensor
    arr: dict[str, np.ndarray]
    pf: np.ndarray
    pi: np.ndarray
    event: Any = None  # torch.cuda.Event of the last host->device copy out of ``buf``
    prepared_for: np.ndarray | None = None
    rows: Any = None  # spire.featrows: (code, val, n0)


@dataclass(eq=False)
class _Res:
    """Static device buffers (and the graph) of one padded micro-batch shape."""

    shape: BatchShape
    dev: Tensor
    views: dict[str, Tensor]
    pf: Tensor
    pi: Tensor
    stages: list[_Stage] = field(default_factory=list)
    k: int = 0
    consumed: Any = None  # last use of dev on the compute stream when copies are overlapped
    # torch.cuda.CUDAGraph per value of MicroStepper.tempered (the body of a tempered iteration differs)
    graphs: dict[Any, Any] = field(default_factory=dict)  # (tempered, "rows"): inputs from the actor's feature rows
    rows: Any = None  # spire.featrows inputs on the device: (code, val, n0), a region of dev
    tab: Any = None  # spire.featrows.Table of the shape
    seen_modes: set[Any] = field(default_factory=set)
    uses: dict[Any, int] = field(default_factory=dict)  # micro-steps per mode (capture threshold)
    compile_state: dict[Any, str] = field(default_factory=dict)  # async: pending / ready / failed

    def cold_once(self, mode: Any) -> bool:
        if mode in self.seen_modes or mode in self.graphs:
            return False
        self.seen_modes.add(mode)
        return True


class MicroStepper:
    """Runs the PPO micro-steps of a :class:`~spire.learner.Learner` on CUDA (module docstring).

    The learner owns the model, optimiser and the persistent diagnostics accumulator ``acc``; this class
    owns the staging / static buffers, the device-side minibatch scalars :attr:`den` and the graphs."""
    # the iteration has steps with a behaviour temperature != 1 (set by the learner per iteration, spire.temperature)
    tempered: bool = False
    allow_lookahead: bool = False

    teacher: nn.Module | None = None  # the kickstart teacher (spire.kickstart); set in __init__ / set_teacher
    kick_acc: Tensor | None = None
    distil = False  # kickstart phase 0: kick term + value / auxiliary losses only
    _smooth: Tensor | None = None  # kickstart smoothing eps per decision kind
    rules_coef: Tensor | None = None  # spire.rules ("teach" / "free"): the update's removal coefficient, read at replay
    rules_acc: Tensor | None = None
    critic_acc: Tensor | None = None  # the critic's loss sums (WIN, PROG, SURV) of the update (a critic learner)
    critic = False  # a critic learner's stepper (set in __init__; class defaults for steppers built without it)
    draw_k = 0
    nf = NF
    _hl_gauss: bool = False  # HL-Gauss distributional value head (set in __init__; class defaults for __new__ tests)
    _val_edges: Tensor | None = None
    _val_vmin: float = 0.0
    _val_vmax: float = 0.0
    _val_sigma: float = 0.0
    ipw_value: bool = False  # use C_VALW / D_VALW on value loss (confident_unbiased_mode="ipw_value")
    random_ban_input: bool = False  # pack ban_card_ids into static graph input buffer

    def __init__(self, model: nn.Module, tokenizer: Tokenizer, cfg: "PPOConfig", device: torch.device,
                 acc: "_Accum", *, graphs: bool, autocast: bool = True, n_stages: int = 3,
                 compile_model: bool = False, teacher: nn.Module | None = None, kick_acc: Tensor | None = None,
                 rules_coef: Tensor | None = None, rules_acc: Tensor | None = None,
                 critic_acc: Tensor | None = None, ipw_value: bool = False) -> None:
        """``critic_acc`` (iff ``cfg.critic``): the device sums of the critic losses; the micro-batch then carries
        CRIT (:func:`spire.model.packed_layout` with the tower's draw_k), the columns :data:`CRITIC_PF_COLS` and
        the forward is ``forward_critic`` ."""
        if device.type != "cuda":
            raise ValueError("MicroStepper needs a CUDA device")
        self.model, self.tok, self.cfg, self.device, self.acc = model, tokenizer, cfg, device, acc
        self.critic = cfg.critic is not None
        self.ipw_value = ipw_value
        assert self.critic == (critic_acc is not None), "critic loss sums iff ppo.critic"
        mcfg = getattr(model, "config", None)
        self.random_ban_input = bool(mcfg is not None and getattr(mcfg, "random_ban_input", False))
        self._hl_gauss = bool(mcfg is not None and getattr(mcfg, "value_bins", 0) > 0)
        if self._hl_gauss:
            assert cfg.value_clip is None, "model.value_bins > 0 refuses ppo.value_clip"
            assert not cfg.normalize_returns, "model.value_bins > 0 refuses ppo.normalize_returns"
            self._val_edges: Tensor | None = model.val_edges  # type: ignore[assignment]
            self._val_vmin = float(mcfg.value_vmin)  # type: ignore[union-attr]
            self._val_vmax = float(mcfg.value_vmax)  # type: ignore[union-attr]
            self._val_sigma = float(mcfg.value_sigma)  # type: ignore[union-attr]
        else:
            self._val_edges = None
            self._val_vmin = self._val_vmax = self._val_sigma = 0.0
        self.critic_acc = critic_acc
        self.draw_k = getattr(model, "critic").cfg.draw_k if self.critic else 0
        self.nf = NF_CRITIC if self.critic else NF
        # torch.compile of the forward (dynamic shapes; the loss stays eager). Compiling inside a graph capture is not
        # allowed, so with graphs every capture is preceded by an eager warm-up step (which may recompile).
        self.compiled = compile_model
        self._fp: Any = None  # frontpack.Caps: host-checked row capacities per shape
        self._fp_now: tuple[int, ...] | None = None  # capacities of the micro-step being run / captured
        self._fp_lost: Tensor | None = None  # rows over capacity (stays 0; read by stats)
        self._ext: Any = None  # the learner's own feature extraction
        self._rows_now: Any = None  # (table, inputs) while the micro-step takes ``pre`` from the actor's rows
        self._rows_spec: Any = None
        self._rows_cap: dict[BatchShape, int] = {}
        self.rows_micros = self.rows_fallbacks = self.rows_regrows = 0
        self.pool_sealed = False
        self.static_hits = self.static_misses = 0
        self._warm_shapes: dict[int, list[BatchShape]] = {}
        self._overflow: dict[tuple[int, int], BatchShape] = {}
        self.delay_capture = False
        self.cold_steps = 0
        self._fwd_cold: Any = None
        # compile accounting (cumulative; per card): eager steps of shapes below the capture threshold or
        # waiting for a background compile, compiles started / finished / failed in the background, their seconds,
        # and the seconds of captures on the critical path (inline compile+capture; target ~0 with RL_ASYNC_COMPILE)
        self.eager_fallbacks = 0
        self.compiles_started = 0
        self.compiles_done = 0
        self.compiles_failed = 0
        self.compile_bg_s = 0.0
        self.capture_inline_s = 0.0
        self.capture_deferred = 0  # ready shapes run eager because another capture / compile held CAPTURE_LOCK
        self.fwd: nn.Module = torch.compile(model, dynamic=True) if compile_model else model  # type: ignore[assignment]
        self._fwd_eager: Any = model  # FLOP count: the uncompiled forward
        # rl: RL_FK_LEARNER=core -> fastkern: parameter-free feature extraction by FastExtractor (inductor +
        # Triton map-DP, no grad) and the learned core compiled (fk.optimize_core "core" train variant: same forward)
        fk_core = os.environ.get("RL_FK_LEARNER", "")
        if fk_core and not compile_model and not self.critic:
            import fk  # fastkern
            ext = fk.FastExtractor(model, core="eager")
            if fk_core == "regional":  # compile one transformer Block (reused by every layer), the rest eager
                fk.optimize_core(None, "regional", nets=[model])
                core = lambda x, pre: model._forward(x, _pre=pre)[0]  # noqa: E731
            else:
                ckw = dict(fk._compile_kw(fk_core))
                lp_opts = _lp_inductor_opts()
                if lp_opts:  # inductor options of the learner's core compile only (actors unaffected)
                    ckw["options"] = lp_opts
                # one code object (this lambda) is compiled once per (device, dynamic-shape regime): with
                # replicas every card adds its own guarded graphs (~3 each: int32-indexing and size-range guards), so
                # several cards pass dynamo's default recompile_limit (8) and the later frames fell back to eager
                import torch._dynamo as _dyn
                for _k in ("recompile_limit", "cache_size_limit"):
                    if hasattr(_dyn.config, _k):
                        setattr(_dyn.config, _k, max(int(getattr(_dyn.config, _k)), 64))
                if hasattr(_dyn.config, "accumulated_recompile_limit"):
                    _dyn.config.accumulated_recompile_limit = max(int(_dyn.config.accumulated_recompile_limit), 1024)
                core = torch.compile(lambda x, pre: model._forward(x, _pre=pre)[0], **ckw)

            if frontpack.ON:  # same-math front end (packed branches / merged projections / one-pass bag gradient)
                if frontpack.CAPPED:
                    self._fp = frontpack.Caps(model)
                self._fp_lost = torch.zeros((), dtype=torch.long, device=device)

            def fp_pre(views: Any, pre: Any, now: Any = None) -> Any:
                if frontpack.ON:
                    fp = pre["fp"] = frontpack.prepare(model, views, self._fp_now if now is None else now[1])
                    lost = fp.pop("lost")
                    if now is not None:
                        return pre
                    self._fp_lost += lost
                    if frontpack.CHECK:
                        self._fp_lost += frontpack.outside(pre, views["types"])
                return pre

            self._ext = ext

            def fwd(views: Any, now: Any = None) -> Any:
                with torch.no_grad():
                    rw = self._rows_now if now is None else now[0]
                    pre = fp_pre(views, ext(views) if rw is None else featrows.decode(rw[0], views, *rw[1]), now)
                return core(views, pre)
            self.fwd = fwd  # type: ignore[assignment]

            def fwd_eager(views: Any) -> Any:  # FLOP count: FastExtractor outside the counter, core eager
                from torch.utils._python_dispatch import _disable_current_modes
                with _disable_current_modes(), torch.no_grad():
                    pre = fp_pre(views, ext(views))
                return model._forward(views, _pre=pre)[0]
            self._fwd_eager = fwd_eager
            # the cold (first-use / rare-shape) path must not trace or compile anything on any card: the
            # extractor of fwd_eager is the inductor-compiled FastExtractor (its ~21 pieces recompile per new shape
            # and card), so cold steps use an all-eager twin (same pieces uncompiled, no Triton map-DP kernels)
            ext_cold = fk.FastExtractor(model, compile=False, triton_dp=False, core="eager")

            def fwd_cold(views: Any) -> Any:
                with torch.no_grad():
                    rw = self._rows_now
                    pre = fp_pre(views, ext_cold(views) if rw is None else featrows.decode(rw[0], views, *rw[1]))
                return model._forward(views, _pre=pre)[0]
            if fk_core == "core":
                self._fwd_cold = fwd_cold
            # Only the FK core has a matching eager extractor + uncompiled forward.
            self.delay_capture = not _STATIC_POOL and fk_core == "core" and os.getenv("RL_DELAY_CAPTURE", "0") == "1"
            self.compiled = True  # warm-up (= any recompilation) before every graph capture
        # a critic learner's forward: ``forward_critic`` (torch.compile wraps ``forward`` only, so the critic entry is
        # compiled on its own; tree p7)
        self.fwd_critic: Any = ((torch.compile(model.forward_critic, dynamic=True) if compile_model  # type: ignore[operator]
                                 else model.forward_critic) if self.critic else None)
        self._choice_verb_slot = tokenizer.layout.slot(Ent.ACTION, ActionCol.VERB)
        self._exploration = (torch.as_tensor(exploration_table(cfg.exploration_by_kind), device=device)
                             if cfg.exploration_by_kind else None)
        self._uniform_kl = (torch.as_tensor(kind_coefficients(cfg.uniform_kl_by_kind), device=device)
                            if cfg.uniform_kl_by_kind else None)
        self.graphs = graphs
        self.autocast = autocast
        self.n_stages = n_stages
        self.den = torch.zeros(len(DEN_COLS), device=device)
        self._den_host = [torch.zeros(len(DEN_COLS), pin_memory=True) for _ in range(4)]
        self._den_ev: list[Any] = [None] * 4
        self._den_k = 0
        # A's KL is known before clipping, AdamW, EMA and the copy back to B. Read
        # only this prefix of the CUDA stream when deciding whether to enqueue more work.
        self.stop_host = torch.empty((), dtype=torch.bool, pin_memory=True)
        self.stop_divisor = torch.empty((), device=device, dtype=torch.float64)
        self.kl_ready = torch.cuda.Event()
        self.stop_pending = False
        self._saved_sums: list[Tensor] = []
        self.next_micros: tuple[np.ndarray, list[tuple[int, np.ndarray]]] | None = None
        self.mb_kl = torch.zeros((), device=device)  # minibatch KL sum (early stop)
        # kickstart (spire.kickstart): the frozen teacher, run eagerly under no_grad on the micro-batch's static inputs
        # (inside the captured graph), this update's (pi_coef, v_coef) and the learner's metric sums
        self.teacher = teacher
        self.kick_coef = torch.zeros(2, device=device)
        self.kick_acc = kick_acc
        assert teacher is None or kick_acc is not None
        self.distil = cfg.kickstart.on and cfg.kickstart.phase == 0
        self._smooth = smooth_table(cfg.kickstart, device)
        # spire.rules: the learner's live coefficient and metric sums (both or neither: rules_mode != "mask")
        assert (rules_coef is None) == (rules_acc is None)
        self.rules_coef, self.rules_acc = rules_coef, rules_acc
        self.pool = torch.cuda.graph_pool_handle() if graphs else None
        self._caps: dict[tuple[int, int], BatchShape] = {}
        self._res: dict[BatchShape, _Res] = {}
        self.captures = 0
        self._side: torch.cuda.Stream | None = None  # capture stream
        self.micro_steps = 0
        self.padded_samples = 0
        # MFU (RL_LP_FLOPS=1): FLOPs per captured shape (counted once, eagerly, during the capture warm-up)
        # times replays; tokens real vs padded
        self.flops_total = 0.0
        self.flops_useful = 0.0
        self.tokens_real = 0
        self.tokens_padded = 0
        self.flops_missing = 0
        self._flops_shape: dict[BatchShape, Any] = {}  # bench (RL_LP_FLOPS_PROFILE): measured counts per shape
        # deployed: FLOPs from the offline-fitted coefficients (optional spire/flops_coef.json) x shapes run; no profiling
        self._flops_on = mfu.coef_ok(getattr(model, "config", None)) and not self.critic
        # One device input buffer for every shape (replays and their input copies are ordered on one stream, so
        # the shapes' static inputs may alias); a larger shape appends a new buffer, captured graphs keep theirs.
        self.copy_stream: torch.cuda.Stream | None = None
        self.shared_input = False
        self._shared: list[Tensor] = []

    # ------------------------------------------------------------------ minibatch scalars
    def set_den(self, pol: float, win: float, floors: float, hp: float, n_all: float, v_scale: float,
                epoch0: bool, val_w: float | None = None) -> None:
        k = self._den_k
        self._den_k = (k + 1) % len(self._den_host)
        if self._den_ev[k] is not None:
            self._den_ev[k].synchronize()
        h = self._den_host[k]
        h.copy_(torch.tensor([pol, win, floors, hp, n_all, v_scale, float(epoch0),
                              n_all if val_w is None else val_w], dtype=torch.float32))
        self.den.copy_(h, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        self._den_ev[k] = ev

    # ------------------------------------------------------------------ kickstart
    def set_kick(self, pi_coef: float, v_coef: float) -> None:
        """This update's kickstart coefficients (read by the captured graphs at replay)."""
        self.kick_coef[0].fill_(pi_coef)
        self.kick_coef[1].fill_(v_coef)

    def set_teacher(self, teacher: nn.Module | None) -> None:
        """Change the teacher; every captured graph is dropped (recaptured at its next use, into a new pool: a pool
        whose graphs are all gone cannot be captured into again)."""
        self.teacher = teacher
        for r in self._res.values():
            r.graphs.clear()
            r.seen_modes.clear()
            r.uses.clear()
        if self.graphs:
            self.pool = torch.cuda.graph_pool_handle()

    # ------------------------------------------------------------------ actor feature rows (spire.featrows)
    @property
    def _mode(self) -> Any:
        """Key of the captured graph: the tempered flag, and whether ``pre`` comes from the actor's rows."""
        return self.tempered if self._rows_now is None else (self.tempered, "rows")

    def _rows_need(self, blk: SampleBlock, idx: np.ndarray) -> int:
        """Entries of the micro-batch; -1: some sample has none (or no spec yet / another version): extract here."""
        if not featrows.IN or self._ext is None or not blk.m_tag:
            return -1
        if self._rows_spec is not None and blk.m_tag != self._rows_spec.tag:
            return -1
        n = blk.m_n[idx]
        return -1 if (n < 0).any() else int(n.sum())

    def _rows_ready(self, need: int, shape: BatchShape) -> Any:
        """Mode key of a micro-batch already prepared for its shape, None if a buffer or the spec is missing."""
        if need < 0:
            return self.tempered
        if self._rows_spec is None or need > self._rows_cap.get(shape, -1):
            return None
        return (self.tempered, "rows")

    @torch.no_grad()
    def _rows_make_spec(self, views: Any) -> None:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.autocast, cache_enabled=False):
            self._rows_spec = featrows.Spec(self._ext(views))

    @torch.no_grad()
    def attach_rows(self, blk: SampleBlock) -> None:
        """Give ``blk`` the packed rows an actor would have sent (tests; warm-up on a dump without them)."""
        bk = self.tok.bucket_of(blk.counts[:, 0])
        parts: list[Any] = [None] * len(blk)
        for t in np.unique(bk):
            ix = np.flatnonzero(bk == t)
            chunk = max(8, min(256, 24576 // int(t)))
            for lo in range(0, len(ix), chunk):
                idx = ix[lo:lo + chunk]
                nat = self.tok.shape_block(blk, idx)
                shape = BatchShape(max(8, round_dim(len(idx), 8)), nat.tokens, round_dim(nat.actions, 8),
                                   round_dim(nat.kids, 64), round_dim(nat.vars, 64), round_dim(nat.edges, 64),
                                   round_dim(nat.rows, 256))
                layout, nb = packed_layout(shape, self.tok.width, self.draw_k, random_ban_input=self.random_ban_input)
                buf = torch.empty(nb, dtype=torch.uint8)
                self.tok.collate_block_into(blk, idx, shape, {k: v.numpy() for k, v in packed_views(buf, layout).items()})
                views = packed_views(buf.to(self.device), layout)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.autocast, cache_enabled=False):
                    pre = self._ext(views)
                    if self._rows_spec is None:
                        self._rows_spec = featrows.Spec(pre)
                    tab = featrows.Table(self._rows_spec, shape.batch, shape.tokens, shape.actions, shape.kids, shape.rows,
                                         self.device)
                    e = featrows.encode_cuda(tab, views, pre, featrows.cap_for(shape.batch, shape.tokens))
                got = featrows.to_host(e)
                if got is None:
                    continue
                for i, p in zip(idx.tolist(), featrows.split(*got)):
                    parts[i] = p
        none = np.zeros(0, np.uint32), np.zeros(0, np.float32)
        blk.set_mech(np.concatenate([(p or none)[0] for p in parts]), np.concatenate([(p or none)[1] for p in parts]),
                     np.fromiter((-1 if p is None else len(p[0]) for p in parts), np.int32, len(parts)),
                     self._rows_spec.tag)

    # ------------------------------------------------------------------ shapes / buffers
    def seal_pool(self) -> None:
        # Never alias buffers across devices or across different token widths.
        if self.pool_sealed or not (_STATIC_POOL and self.graphs and self._fwd_cold is not None):
            return
        for shape, r in self._res.items():
            if r.graphs:
                self._warm_shapes.setdefault(shape.tokens, []).append(shape)
        for group in self._warm_shapes.values():
            group.sort(key=lambda s: (s.batch, s.rows))
        self.pool_sealed = True

    def _warm_fit(self, nat: BatchShape, cap: int, blk: SampleBlock, idx: np.ndarray) -> BatchShape | None:
        need = self._rows_need(blk, idx)

        def ready(s: BatchShape) -> bool:  # graph of this mode, and its row capacities hold the micro-batch
            r, mode = self._res.get(s), self._rows_ready(need, s)
            return (r is not None and mode is not None and mode in r.graphs
                    and (self._fp is None or self._fp.fits(s, blk, idx)))
        limit = min(max(8, cap), max(8, (nat.batch * 5 + 3) // 4))
        for s in self._warm_shapes.get(nat.tokens, ()):
            if s.batch > limit:
                break
            if s.fits(nat) and ready(s):
                return s
        # A promoted overflow graph can also be prepacked and replayed speculatively.
        other = self._overflow.get((pad_batch(nat.batch, cap), nat.tokens))
        if other is not None and other.fits(nat) and ready(other):
            return other
        return None

    def shape_for(self, nat: BatchShape, cap: int, blk: SampleBlock, idx: np.ndarray) -> BatchShape:
        B = pad_batch(nat.batch, cap)
        need = BatchShape(B, nat.tokens, round_dim(nat.actions, 8), round_dim(nat.kids, 64), round_dim(nat.vars, 64),
                          round_dim(nat.edges, 64), round_dim(nat.rows, 256))
        key = (B, nat.tokens)
        if self.pool_sealed:
            hit = self._warm_fit(nat, cap, blk, idx)
            if hit is not None:
                return hit
        table = self._overflow if self.pool_sealed else self._caps
        cur = table.get(key)
        if cur is not None and cur.fits(need):
            return cur
        h = _LP_HEADROOM or 1.25
        if cur is not None:  # superseded: a larger shape for the same (batch, tokens); grow with 25% headroom
            if not self.pool_sealed or cur not in self._warm_shapes.get(cur.tokens, ()):
                self._res.pop(cur, None)
            grown = [max(x, y) for x, y in zip(cur.astuple(), need.astuple())]
            lo = (8, 8, 8, 64, 64, 64, 256)
            need = BatchShape(*grown[:2], *(round_dim(int(v * h), m) if v > c else v
                                            for v, c, m in zip(grown[2:], cur.astuple()[2:], lo[2:])))
        elif _LP_HEADROOM or _STATIC_POOL:  # a new (batch, tokens) key starts with the headroom too (fewer later regrowths)
            lo = (8, 8, 8, 64, 64, 64, 256)
            need = BatchShape(*need.astuple()[:2], *(round_dim(int(v * h), m)
                                                     for v, m in zip(need.astuple()[2:], lo[2:])))
        while self.pool_sealed and need in self._warm_shapes.get(need.tokens, ()):
            need = dataclasses.replace(need, rows=need.rows + 256)
        table[key] = need
        return need

    def _resources(self, shape: BatchShape) -> _Res:
        r = self._res.get(shape)
        if r is not None:
            return r
        layout, nb = packed_layout(shape, self.tok.width, self.draw_k, random_ban_input=self.random_ban_input)
        B = shape.batch
        NF = self.nf  # noqa: N806  (a critic learner: PF_COLS + CRITIC_PF_COLS)
        off_f = -(-nb // _ALIGN) * _ALIGN
        off_i = off_f + -(-(B * NF * 4) // _ALIGN) * _ALIGN
        size = off_i + B * 2 * 8
        cap = self._rows_cap.get(shape, 0)  # the actor's feature rows: n0 (B + 1), code, val
        off_r = -(-size // _ALIGN) * _ALIGN
        off_c = off_r + -(-(B + 1) * 8 // _ALIGN) * _ALIGN
        if cap:
            size = off_c + cap * 8

        def rows_views(b: Tensor) -> Any:
            return (b[off_c:off_c + cap * 4].view(torch.int32), b[off_c + cap * 4:off_c + cap * 8].view(torch.float32),
                    b[off_r:off_r + (B + 1) * 8].view(torch.int64)) if cap else None
        if self.shared_input:
            if not self._shared or self._shared[-1].numel() < size:
                grow = int(1.5 * self._shared[-1].numel()) if self._shared else 0
                self._shared.append(torch.empty(max(size, grow), dtype=torch.uint8, device=self.device))
            dev = self._shared[-1][:size]
        else:
            dev = torch.empty(size, dtype=torch.uint8, device=self.device)
        views = packed_views(dev, layout)
        r = _Res(shape, dev, views, dev[off_f:off_f + B * NF * 4].view(torch.float32).view(B, NF),
                 dev[off_i:off_i + B * 16].view(torch.int64).view(B, 2))
        r.rows = rows_views(dev)
        for _ in range(self.n_stages):
            buf = torch.empty(size, dtype=torch.uint8, pin_memory=True)
            hv = packed_views(buf, layout)
            r.stages.append(_Stage(buf, {k: v.numpy() for k, v in hv.items()},
                                   buf[off_f:off_f + B * NF * 4].view(torch.float32).view(B, NF).numpy(),
                                   buf[off_i:off_i + B * 16].view(torch.int64).view(B, 2).numpy(),
                                   rows=None if not cap else tuple(x.numpy() for x in rows_views(buf))))
        self._res[shape] = r
        return r

    def stage_stop(self, total: Tensor, count: float, threshold: float) -> None:
        # Match Python's float(total) / count > threshold, including strict
        # comparison at the boundary. A NaN does not request an early stop.
        # Use a device divisor: the scalar CUDA division kernel may replace a
        # host divisor by its reciprocal, changing a comparison by one double ULP.
        self.stop_divisor.fill_(count)
        stop = total.to(torch.float64).div(self.stop_divisor).gt(threshold)
        self.stop_host.copy_(stop, non_blocking=True)
        self.kl_ready.record(torch.cuda.current_stream(total.device))

    def should_stop(self) -> bool:
        self.kl_ready.synchronize()
        return self.stop_host.item()

    def already_captured(self, blk: SampleBlock, idx: np.ndarray, bucket: int) -> bool:
        """A speculative backward may only replay a graph already in this shape cache."""
        nat = self.tok.shape_block(blk, idx)
        cap = batch_cap(self.cfg, bucket)
        shape = self._warm_fit(nat, cap, blk, idx) if self.pool_sealed else self._caps.get((pad_batch(nat.batch, cap), nat.tokens))
        if shape is None or not shape.fits(nat) or (self._fp is not None and not self._fp.fits(shape, blk, idx)):
            return False
        r = self._res.get(shape)
        mode = self._rows_ready(self._rows_need(blk, idx), shape)
        return r is not None and mode is not None and mode in r.graphs

    def replay_is_pure_backward(self) -> bool:
        """Extra replays may mutate only registered diagnostic sums and persistent gradients."""
        model = self.model
        if type(model) is not SpireNet or model.config.id_dropout or torch.is_anomaly_enabled():
            return False
        if self.teacher is not None or self.critic:
            return False
        hooks = torch.nn.modules.module
        if (hooks._global_forward_hooks or hooks._global_forward_pre_hooks or hooks._global_backward_hooks
                or getattr(hooks, "_global_backward_pre_hooks", None)):
            return False
        return (not any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
                        for m in model.modules())
                and not any(p._backward_hooks or getattr(p, "_post_accumulate_grad_hooks", None)
                            for p in model.parameters()))

    def _micro_state(self) -> list[Tensor]:
        tensors = [*self.acc.tensors(), self.den, self.mb_kl]
        if self.rules_acc is not None:
            tensors.append(self.rules_acc)
        if self.kick_acc is not None:
            tensors.append(self.kick_acc)
        return tensors

    def save_micro_state(self) -> tuple[int, int]:
        tensors = self._micro_state()
        if not self._saved_sums:
            self._saved_sums = [torch.empty_like(t) for t in tensors]
        torch._foreach_copy_(self._saved_sums, tensors)
        return self.micro_steps, self.padded_samples

    def restore_micro_state(self, counters: tuple[int, int]) -> None:
        torch._foreach_copy_(self._micro_state(), self._saved_sums)
        self.micro_steps, self.padded_samples = counters

    def prepack(self, blk: SampleBlock, idx: np.ndarray, pf: np.ndarray, pi: np.ndarray, bucket: int) -> None:
        """Use an idle pinned slot while the previous minibatch's stop test is pending.

        Do not grow a shape, advance the ring, or launch model work. The caller
        reuses this exact indices object only if the next minibatch is accepted.
        """
        nat = self.tok.shape_block(blk, idx)
        key = (pad_batch(nat.batch, batch_cap(self.cfg, bucket)), nat.tokens)
        shape = (self._warm_fit(nat, batch_cap(self.cfg, bucket), blk, idx) if self.pool_sealed
                 else self._caps.get(key))
        if shape is None or not shape.fits(nat) or (self._fp is not None and not self._fp.fits(shape, blk, idx)):
            return
        need = self._rows_need(blk, idx)
        if self._rows_ready(need, shape) is None:
            return
        r = self._res.get(shape)
        if r is None or r.consumed is None or self.copy_stream is None or self.shared_input:
            return
        slot = r.stages[r.k]
        if slot.prepared_for is not None or (slot.event is not None and not slot.event.query()):
            return
        self._fill(slot, blk, idx, shape, pf[idx], pi[idx], None, need)
        self._upload(r, slot, self.copy_stream)
        slot.prepared_for = idx

    def _upload(self, r: _Res, slot: _Stage, stream: torch.cuda.Stream) -> None:
        stream.wait_event(r.consumed)
        with torch.cuda.stream(stream):
            r.dev.copy_(slot.buf, non_blocking=True)
            if slot.event is None:
                slot.event = torch.cuda.Event()
            slot.event.record(stream)

    def _fill(self, st: _Stage, blk: SampleBlock, idx: np.ndarray, shape: BatchShape,
              pf_rows: np.ndarray, pi_rows: np.ndarray, crit_rows: np.ndarray | None, rows: int = -1) -> None:
        b = len(idx)
        if rows >= 0:  # the samples' packed feature rows back to back
            code, val, n0 = st.rows
            n0[0] = 0
            np.cumsum(blk.m_n[idx], out=n0[1:b + 1])
            n0[b + 1:] = rows
            a, z = blk.m0[idx].tolist(), blk.m0[np.asarray(idx) + 1].tolist()
            np.concatenate([blk.m_code[i:j] for i, j in zip(a, z)], out=code[:rows], casting="unsafe")
            np.concatenate([blk.m_val[i:j] for i, j in zip(a, z)], out=val[:rows])
        self.tok.collate_block_into(blk, idx, shape, st.arr)
        st.pf[:b] = pf_rows
        st.pf[:b, C_G0:C_G0 + 4] = local_groups(pf_rows[:, C_G0:C_G0 + 4], np.asarray(idx, np.int64))
        st.pf[b:] = 0.0
        st.pi[:b] = pi_rows
        st.pi[b:] = 0
        if crit_rows is not None:
            st.arr["crit"][:b] = crit_rows
            st.arr["crit"][b:] = empty_crit(shape.batch - b, self.draw_k)

    # ------------------------------------------------------------------ one micro-batch
    def run(self, blk: SampleBlock, idx: np.ndarray, pf_rows: np.ndarray, pi_rows: np.ndarray, bucket: int,
            crit_rows: np.ndarray | None = None) -> None:
        """One micro-step over samples ``idx`` of ``blk`` with their training columns ``pf_rows`` (b, NF)
        float32 and ``pi_rows`` (b, 2) int64 (action, kind); gradients accumulate into ``.grad``. A critic
        learner: ``crit_rows`` (b, 2 + K) int16, the samples' CRIT."""
        assert (crit_rows is not None) == self.critic, "CRIT rows iff a critic learner"
        _t = lpprof.t0()
        nat = self.tok.shape_block(blk, idx)
        shape = self.shape_for(nat, batch_cap(self.cfg, bucket), blk, idx)
        need = self._rows_need(blk, idx)
        if need >= 0 and need > self._rows_cap.get(shape, -1):  # first use of rows by this shape, or over capacity
            self.rows_regrows += shape in self._rows_cap
            self._rows_cap[shape] = -(-max(int(need * 1.35), int(1.1 * shape.batch * (8 * shape.tokens + 300))) // 4096) * 4096
            self._res.pop(shape, None)
        r = self._resources(shape)
        if self._fp is not None:
            if self._fp.ensure(shape, blk, idx):  # over a row capacity: larger one, so this shape is captured again
                r.graphs.clear()
            self._fp_now = self._fp.caps[shape]
        st = r.stages[r.k]
        r.k = (r.k + 1) % len(r.stages)
        uploaded = st.prepared_for is idx
        _t = lpprof.add("run.shape", _t)
        if not uploaded:
            if st.event is not None:
                st.event.synchronize()
            _t = lpprof.add("run.stage_wait", _t)
            self._fill(st, blk, idx, shape, pf_rows, pi_rows, crit_rows, need)
            _t = lpprof.add("run.fill", _t)
        st.prepared_for = None
        b = len(idx)
        copy_stream = self.copy_stream
        if copy_stream is None or self.shared_input:
            r.dev.copy_(st.buf, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            st.event = ev
        else:
            # An input of a different shape can be transferred while backward
            # runs. Reusing this shape's device buffer must wait for its last replay.
            compute = torch.cuda.current_stream(self.device)
            if r.consumed is None:
                r.dev.record_stream(copy_stream)
                r.consumed = torch.cuda.Event()
                r.consumed.record(compute)
            if not uploaded:
                self._upload(r, st, copy_stream)
            compute.wait_event(st.event)
        if need >= 0 and self._rows_spec is None:  # versions must agree: known after one extraction here
            self._rows_make_spec(r.views)
            if blk.m_tag != self._rows_spec.tag:
                print(f"[featrows] rows of version {blk.m_tag}, learner {self._rows_spec.tag}: extracting here", flush=True)
                need = -1
        if need >= 0 and r.tab is None:
            r.tab = featrows.Table(self._rows_spec, shape.batch, shape.tokens, shape.actions, shape.kids, shape.rows,
                                   self.device)
        self._rows_now = (r.tab, r.rows) if need >= 0 else None
        self.rows_micros += need >= 0
        self.rows_fallbacks += featrows.IN and need < 0
        mode = self._mode
        self.micro_steps += 1
        self.padded_samples += shape.batch - b
        _t = lpprof.add("run.upload", _t)
        if self.pool_sealed:
            if mode in r.graphs:
                self.static_hits += 1
            else:
                self.static_misses += 1
        miss = mode not in r.graphs
        cold = False
        if miss and self.pool_sealed:
            # Distribution drift: promote recurring overflow to an eager CUDA graph,
            # never to a new Dynamo specialization. Once-only shapes stay eager.
            r.uses[mode] = r.uses.get(mode, 0) + 1
            cold = r.uses[mode] < 3
        elif miss and self.graphs and self.delay_capture:
            cold = not self._gate(r, mode)
        if cold:
            # below the reuse threshold, rare / oversize, or its background compile not ready yet: one real
            # eager update (no Dynamo trace, no Inductor compile, no capture) on any card
            self._body(r, cold=True)
            self.cold_steps += 1
            _t = lpprof.add("run.cold", _t)
        elif not self.graphs:
            self._body(r)
            _t = lpprof.add("run.eager", _t)
        else:
            if mode not in r.graphs:
                t_c = time.perf_counter()
                if self.delay_capture and _ASYNC_COMPILE:
                    try:
                        self._capture_locked(r)  # _gate holds CAPTURE_LOCK for us
                    finally:
                        CAPTURE_LOCK.release()
                else:
                    self._capture(r)
                self.capture_inline_s += time.perf_counter() - t_c
                _t = lpprof.add("run.capture", _t)
            r.graphs[mode].replay()
            _t = lpprof.add("run.replay", _t)
            lpprof.shape(self.device.index, shape.batch, shape.tokens, b)
        if self._flops_on:
            self._flops_add(shape, int(blk.counts[np.asarray(idx, np.int64), 0].sum()), b)
        elif _STATIC_POOL:
            self.tokens_real += int(blk.counts[idx, 0].sum())
            self.tokens_padded += shape.batch * shape.tokens
        if r.consumed is not None:
            r.consumed.record(torch.cuda.current_stream(self.device))

    def _body(self, r: _Res, *, cold: bool = False) -> None:
        """Forward + PPO loss + backward + diagnostics of the micro-batch in ``r``'s static buffers."""
        # This also covers _capture_locked warm-up AND the body recorded in the graph.
        cold = cold or self.pool_sealed
        cfg, den, acc = self.cfg, self.den, self.acc
        views = r.views
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.autocast, cache_enabled=False):
            if self.critic:  # forward_critic: the same trunk outputs plus the tower's
                views = {k: v for k, v in r.views.items() if k != "crit"}
                out = self.fwd_critic(views, r.views["crit"])
            else:
                out = (self._fwd_cold or self._fwd_eager)(views) if cold else self.fwd(views)
            if self.teacher is not None:
                with torch.no_grad():
                    t_out = self.teacher(views)
                out = {**out, "teacher_logits": t_out["logits"], "teacher_value": t_out["value"]}
        out = {k: v.float() for k, v in out.items()}
        pf, pi = r.pf, r.pi
        G = pf[:, C_G0:C_G0 + 4].long()
        logits = joint_matrix(out["logits"], G, float("-inf"))  # each decision's seats side by side (jointseat)
        legal = torch.isfinite(logits)
        reference_probs = (choice_uniform_probs(
            legal,
            joint_matrix(batch_choice_keys(r.views, self._choice_verb_slot,
                                           exclude_discard_potion=cfg.exclude_discard_potion_uniform), G, -1),
        ) if cfg.exploration_choice_uniform else None)
        eps = None if self._exploration is None else self._exploration[pi[:, 1]]
        logp_all = legal_uniform_log_probs(logits, eps, reference_probs)
        # the behaviour's log q of every row, with the stored temperature of the step (spire.temperature)
        logp_beh = tempered_log_probs(logits, pf[:, C_BTEMP], eps, reference_probs) if self.tempered else logp_all
        if cfg.potion_exploration > 0.0:
            pot_mask = joint_matrix(batch_potion_mask(r.views, self._choice_verb_slot), G, False)
            logp_beh = potion_mix_log_probs(logp_beh, legal, pot_mask, pf[:, C_POTEPS])
        a = pi[:, 0]
        valid = pf[:, C_VALID] > 0
        chosen_legal = legal.gather(1, a[:, None]).squeeze(1)
        pm = (pf[:, C_POL] > 0) & chosen_legal
        logp_b = pf[:, C_LOGP]
        chosen = logp_beh.gather(1, a[:, None]).squeeze(1)
        if cfg.taste.on or cfg.plans.commit_on:
            chosen = taste_log_prob(chosen, pf[:, C_TKEEP], pf[:, C_TADD])
        logp = torch.where(pm, chosen, logp_b)
        log_ratio = logp - logp_b
        ratio = log_ratio.exp()
        adv = pf[:, C_ADV]
        if cfg.decoupled_clip_anchor:
            logp_ref = torch.where(pm, pf[:, C_REF], logp_b)
            log_ratio_ref = logp - logp_ref
            ratio_ref = log_ratio_ref.exp()
            anchor_weight = (logp_ref - logp_b).exp()
            surr = torch.minimum(ratio * adv, anchor_weight * ratio_ref.clamp(1 - cfg.clip, 1 + cfg.clip) * adv)
        else:
            log_ratio_ref, ratio_ref = log_ratio, ratio
            surr = torch.minimum(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv)
        pmf = pm.float()
        loss_pi = -(surr * pmf).sum() / den[D_POL]
        if self.distil:  # kickstart phase 0: no PPO surrogate, entropy bonus or uniform barrier
            loss_pi = logits.new_zeros(())
        probs = torch.where(legal, logp_all.exp(), 0.0)
        ent = -(probs * logp_all).sum(-1)
        ent_n = ent / pf[:, C_LOGL].clamp_min(1e-6)
        base_logp = legal_uniform_log_probs(logits) if self._exploration is not None else logp_all
        base_ent = -(torch.where(legal, base_logp.exp(), 0.0) * base_logp).sum(-1)
        base_ent_n = base_ent / pf[:, C_LOGL].clamp_min(1e-6)
        bonus = ((ent_n if cfg.ent_normalize else ent) * pf[:, C_ENT] * pmf).sum() / den[D_POL]
        if self.distil:
            bonus = logits.new_zeros(())
        uniform_ce = logits.new_zeros(())
        if self._uniform_kl is not None and not self.distil:
            uniform_ce = (uniform_cross_entropy(logits, reference_probs)
                          * self._uniform_kl[pi[:, 1]] * pmf).sum() / den[D_POL]
        v = out["value"]
        ret = pf[:, C_RET]
        vw = pf[:, C_VALW] if self.ipw_value else pf[:, C_VALID]
        v_den = den[D_VALW] if self.ipw_value else den[D_ALL]
        if self._hl_gauss:
            assert self._val_edges is not None
            p_tgt = hl_gauss_probs(ret, self._val_edges, self._val_vmin, self._val_vmax, self._val_sigma)
            ce = -(p_tgt * F.log_softmax(out["value_logits"], dim=-1)).sum(-1)
            loss_v = (ce * vw).sum() / v_den
        else:
            err2 = (v - ret).square()
            if cfg.value_clip is not None:
                v_old = pf[:, C_VOLD]
                v_c = v_old + (v - v_old).clamp(-cfg.value_clip, cfg.value_clip)
                err2 = torch.maximum(err2, (v_c - ret).square())
            loss_v = 0.5 * (err2 * vw).sum() / v_den * den[D_VSCALE]
        wm, hm = pf[:, C_WINM], pf[:, C_HPM]
        loss_win = (F.binary_cross_entropy_with_logits(out["pwin_logit"], pf[:, C_WIN], reduction="none")
                    * wm).sum() / den[D_WIN]
        loss_fl = ((out["floors_pred"] - pf[:, C_FLO]).square() * wm).sum() / den[D_FLO]
        loss_hp = ((out["hp_pred"] - pf[:, C_HP]).square() * hm).sum() / den[D_HP]
        loss = (loss_pi - bonus + uniform_ce + cfg.vf_coef * loss_v + cfg.aux_win * loss_win
                + cfg.aux_floors * loss_fl + cfg.aux_hp * loss_hp)
        if self.teacher is not None:
            assert self.kick_acc is not None
            loss = loss + kick_loss(out, pmf, pf[:, C_VALID], den[D_POL], den[D_ALL], self.kick_coef[0],
                                    self.kick_coef[1], self.kick_acc,
                                    None if self._smooth is None else self._smooth[pi[:, 1]])
        if self.distil:
            assert self.kick_acc is not None
            distil_sums(v, ret, pf[:, C_VALID], loss, self.kick_acc)
        if self.rules_coef is not None:  # spire.rules: the removal teach term
            assert self.rules_acc is not None
            loss = loss + teach_loss(out, pf[:, C_VALID], den[D_ALL], self.rules_coef, den[D_E0], self.rules_acc)
        if self.critic:  # the tower's losses (its parameters only: every tensor it reads is detached)
            assert self.critic_acc is not None and cfg.critic is not None
            loss = loss + critic_loss(out, pf[:, C_RWIN], pf[:, C_RPROG], pf[:, C_RSURV], pf[:, C_VALID], den[D_ALL],
                                      cfg.critic.coef, self.critic_acc)
        loss.backward()
        with torch.no_grad():
            kl = ((ratio_ref - 1) - log_ratio_ref) * pmf
            if cfg.decoupled_clip_anchor:
                kl = kl * anchor_weight
            if self.distil:  # no behaviour ratio: zeros for the PPO terms
                kl, ratio_ref = torch.zeros_like(pmf), torch.ones_like(pmf)
            ks = kl.sum()
            self.mb_kl += ks
            cm = pf[:, C_COMBAT] * pmf
            acc.add_combat(-(torch.where(legal, logp_beh.exp(), 0.0) * logp_beh).sum(-1) * cm, base_ent * cm, cm)
            acc.add_micro(den[D_E0], loss_pi, loss_v, loss_win, loss_fl, loss_hp, bonus, ks,
                          ((ratio_ref - 1).abs() > cfg.clip).float().mul(pmf).sum(),
                          (ratio_ref - 1).abs().mul(pmf).sum(),
                          pmf.sum(), pi[:, 1], ent * pmf, ent_n * pmf, pmf, ((~chosen_legal) & valid & (G[:, 0] > 0)).sum(), 0,
                          uniform_ce, base_ent * pmf, base_ent_n * pmf)

    def _gate(self, r: _Res, mode: bool) -> bool:
        """(RL_DELAY_CAPTURE): may ``r`` be captured now for ``mode``? False -> this step runs cold (eager).

        Without RL_ASYNC_COMPILE: the user's rule (first use eager, captured from the second use on; the capture's
        warm-up compiles inline). With RL_ASYNC_COMPILE=1: a shape is compiled only after RL_CAPTURE_MIN_USES uses
        (RL_CAPTURE_MIN_USES_BIG for shapes past Dynamo's int32-indexing / size guards, which need their own graphs)
        and then in a background thread (forward + backward through the compiled model on a copy of the inputs,
        autograd.grad: no .grad / sums touched) while the shape keeps running eager; it is captured only once that
        compile finished, and only if CAPTURE_LOCK is free right now (never waits). True returns holding
        CAPTURE_LOCK in the async mode (released by the caller after the capture)."""
        n = r.uses.get(mode, 0) + 1
        r.uses[mode] = n
        if not _ASYNC_COMPILE:
            return not r.cold_once(mode)
        sh = r.shape
        big = 192 * sh.batch * sh.tokens >= 5242880 or sh.kids > 32766
        need = _MIN_USES_BIG if big else _MIN_USES
        st = r.compile_state.get(mode)
        if st == "ready":
            if CAPTURE_LOCK.acquire(blocking=False):
                return True
            self.capture_deferred += 1
            return False
        if st is None and n >= need and need > 0:
            self._compile_bg(r, mode)
        else:
            self.eager_fallbacks += st is None
        return False

    def _compile_bg(self, r: _Res, mode: bool) -> None:
        r.compile_state[mode] = "pending"
        self.compiles_started += 1
        cur = torch.cuda.current_stream(self.device)
        with torch.no_grad():  # a private copy of the inputs (the static buffers are refilled by later steps)
            views = {k: v.clone() for k, v in r.views.items() if not (self.critic and k == "crit")}
            rw = self._rows_now
            now = (None if rw is None else (rw[0], tuple(x.clone() for x in rw[1])), self._fp_now)
        ev = torch.cuda.Event()
        ev.record(cur)

        def job() -> None:
            t0 = time.perf_counter()
            try:
                with torch.cuda.device(self.device):
                    bg = _bg_stream(self.device)
                    bg.wait_event(ev)
                    with torch.cuda.stream(bg):
                        # grad mode on: AOTAutograd traces the joint graph and (force_non_lazy_backward_lowering,
                        # set at import) compiles the backward now; nothing runs backward here, so the optimizer's
                        # in-place parameter updates on the main thread cannot trip autograd's version checks
                        with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.autocast,
                                                                 cache_enabled=False):
                            out = self.fwd(views, now) if self._ext is not None else self.fwd(views)
                        del out
                    bg.synchronize()
                r.compile_state[mode] = "ready"
                self.compiles_done += 1
            except BaseException as e:  # noqa: BLE001 - the shape stays eager
                r.compile_state[mode] = "failed"
                self.compiles_failed += 1
                print(f"background compile failed on {self.device} {r.shape}: {e!r}", flush=True)
            finally:
                self.compile_bg_s += time.perf_counter() - t0
        _bg_pool().submit(job)

    def _capture(self, r: _Res) -> None:
        """Capture the micro-step graph of ``r``: warm-up on a side stream (cuBLAS / autograd workspaces),
        then capture into the shared pool. The warm-up really runs, so gradients, diagnostics and the KL
        sum are saved first and restored afterwards; the capture itself runs nothing. Holds
        :data:`spire.model.CAPTURE_LOCK` (an actor thread of the same process may capture too)."""
        with CAPTURE_LOCK:
            self._capture_locked(r)

    def _capture_locked(self, r: _Res) -> None:
        params = [p for p in self.model.parameters() if p.requires_grad]
        if any(p.grad is None for p in params):
            raise RuntimeError("MicroStepper: gradient buffers must exist before a capture")
        ptrs = [p.grad.data_ptr() for p in params]  # type: ignore[union-attr]
        if self._side is None:
            self._side = torch.cuda.Stream(self.device)
        if not self.captures or self.compiled:
            # the first capture warms up (cuBLAS handles, autograd / attention workspaces) by really running
            # two micro-steps on the capture stream (a compiled forward: before every capture, so that any
            # recompilation for the new shape happens outside the capture): save and restore what they accumulate
            grads0 = [p.grad.clone() for p in params]  # type: ignore[union-attr]
            acc0 = self.acc.snapshot()
            kl0 = self.mb_kl.clone()
            kick0 = None if self.kick_acc is None else self.kick_acc.clone()
            rules0 = None if self.rules_acc is None else self.rules_acc.clone()
            crit0 = None if self.critic_acc is None else self.critic_acc.clone()
            cur = torch.cuda.current_stream(self.device)
            self._side.wait_stream(cur)
            # The first graph primes cuBLAS/autograd. Later shapes of the
            # deterministic public model need one eager execution to finish
            # any shape-specific compilation before capture. Keep both calls
            # for stochastic or externally instrumented models.
            deterministic = self.copy_stream is not None and self.captures > 0 and self.replay_is_pure_backward()
            with torch.cuda.stream(self._side):
                if mfu.PROFILE and r.shape not in self._flops_shape and not self.critic:  # bench only
                    self._flops_shape[r.shape] = self._count_flops(r)
                for _ in range(1 if deterministic else 2):
                    self._body(r)
            cur.wait_stream(self._side)
            with torch.no_grad():
                for p, g0 in zip(params, grads0):
                    p.grad.copy_(g0)  # type: ignore[union-attr]
                self.acc.restore(acc0)
                self.mb_kl.copy_(kl0)
                if kick0 is not None:
                    self.kick_acc.copy_(kick0)  # type: ignore[union-attr]
                if rules0 is not None:
                    self.rules_acc.copy_(rules0)  # type: ignore[union-attr]
                if crit0 is not None:
                    self.critic_acc.copy_(crit0)  # type: ignore[union-attr]
            del grads0, acc0, kl0, kick0, rules0, crit0
            if self.compiled and not self.pool_sealed:
                # the eager warm-up's blocks (side-stream cache) are not usable by the graph pool: without this the
                # compiled learner holds the largest eager micro-step twice (measured: OOM at a 4.5 GB cap)
                if self.copy_stream is None or self._capture_needs_cache():
                    torch.cuda.empty_cache()
        g = torch.cuda.CUDAGraph()
        capture_graph(g, lambda: self._body(r), pool=self.pool, stream=self._side)
        if [p.grad.data_ptr() for p in params] != ptrs:  # type: ignore[union-attr]
            raise RuntimeError("MicroStepper: a capture replaced gradient buffers (accumulation not in place)")
        r.graphs[self._mode] = g
        self.captures += 1

    def _capture_needs_cache(self) -> bool:
        # When both cards have ample headroom, releasing the allocator cache on
        # each shape change stalls work already enqueued on the other card. Keep
        # it if another entire reserved working set fits, including a process cap.
        free, total = torch.cuda.mem_get_info(self.device)
        reserved = torch.cuda.memory_reserved(self.device)
        limit = torch.cuda.get_per_process_memory_fraction(self.device) * total
        return min(free, limit - reserved) < reserved

    def _count_flops(self, r: _Res) -> float | None:
        """FLOPs (forward + loss + backward; matmul / attention / conv) of one micro-step of ``r``'s shape,
        counted on an eager run of the real staged micro-batch (the caller saves / restores what it accumulates)."""
        fwd = self.fwd
        self.fwd = self._fwd_eager
        try:
            train = mfu.count_flops(lambda: self._body(r))
        finally:
            self.fwd = fwd

        def fwd_only() -> None:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.autocast,
                                                 cache_enabled=False):
                self._fwd_eager(r.views)
        return {"batch": r.shape.batch, "tokens": r.shape.tokens, "train": train, "fwd": mfu.count_flops(fwd_only)}

    def _flops_add(self, shape: BatchShape, real_tokens: int, real_rows: int) -> None:
        f = mfu.shape_flops("train", shape.batch, shape.tokens)
        pad = shape.batch * shape.tokens
        self.tokens_real += real_tokens
        self.tokens_padded += pad
        self.flops_total += f
        self.flops_useful += f * real_tokens / max(pad, 1)  # useful share ~ real / padded tokens

    def stats(self) -> dict[str, Any]:
        out = {"graphs": self.graphs, "captures": self.captures, "cold_steps": self.cold_steps, "graph_shapes": len(self._res),
               "static_hits": self.static_hits, "static_misses": self.static_misses,
               "eager_fallbacks": self.eager_fallbacks, "compiles_started": self.compiles_started,
               "compiles_done": self.compiles_done, "compiles_failed": self.compiles_failed,
               "compile_bg_s": round(self.compile_bg_s, 2), "capture_inline_s": round(self.capture_inline_s, 2),
               "capture_deferred": self.capture_deferred,
               "micro_steps": self.micro_steps, "padded_samples": self.padded_samples}
        if self._fp_lost is not None:
            lost = int(self._fp_lost)
            if lost:
                raise RuntimeError(f"frontpack: {lost} rows over capacity were dropped")
            out.update(fp_regrows=self._fp.regrows if self._fp is not None else 0, fp_lost=lost)
        if featrows.IN:
            out.update(rows_micros=self.rows_micros, rows_fallbacks=self.rows_fallbacks, rows_regrows=self.rows_regrows)
        if self._flops_on:
            out.update(flops_total=self.flops_total, flops_useful=self.flops_useful, tokens_real=self.tokens_real,
                       tokens_padded=self.tokens_padded)
        elif _STATIC_POOL:
            out.update(tokens_real=self.tokens_real, tokens_padded=self.tokens_padded)
        return out

    def flops_profile(self) -> list[dict[str, Any]]:
        """Bench (RL_LP_FLOPS_PROFILE): the measured per-shape counts, for fitting flops_coef.json."""
        return [v for v in self._flops_shape.values() if v and v.get("train") and v.get("fwd")]


def critic_loss(out: dict[str, Tensor], ret_win: Tensor, ret_prog: Tensor, ret_surv: Tensor, valid: Tensor,
                den_all: Tensor | float, coef: tuple[float, float, float], acc: Tensor) -> Tensor:
    """L_crit on one micro-batch: coef_win * BCE(win_logit_c, RET_WIN) + coef_prog *
    0.5 (V_PROG - RET_PROG)^2 + coef_surv * 0.5 (V_SURV - RET_SURV)^2, each a sum over the valid samples divided by
    the minibatch's sample count (means over the minibatch once its micro-batches are summed). ``acc`` (3,) collects
    the three unweighted terms (detached)."""
    vc = out["vc"]
    l_win = (F.binary_cross_entropy_with_logits(out["win_logit_c"], ret_win, reduction="none") * valid).sum() / den_all
    l_prog = (0.5 * (vc[:, 1] - ret_prog).square() * valid).sum() / den_all
    l_surv = (0.5 * (vc[:, 2] - ret_surv).square() * valid).sum() / den_all
    with torch.no_grad():
        acc += torch.stack([l_win, l_prog, l_surv]).detach()
    return coef[0] * l_win + coef[1] * l_prog + coef[2] * l_surv


def ema_weight(decay: float, step: int) -> float:
    """EMA weight of the online parameters at EMA step ``step`` (0-based) with warm-up:
    ``decay_t = min(decay, (1 + t) / (10 + t))`` (py-review 5.1)."""
    return 1.0 - min(decay, (1.0 + step) / (10.0 + step))

