"""Co-op self-play with free seat order: one joint softmax over every candidate seat's legal actions (rl/ fork).

A multi-seat decision (rldist.seatview: one SEAT view per seat that may act, each with only that seat's information
and its own-hand calc) is ONE step: the views are run through the network (batched with the other envs' frames), the
legal-action logits of all views are concatenated and one (seat, action) is sampled from

    q(s, a) = (1 - eps) softmax_{(s, a)}(z_{s,a} / T) + eps reference(s, a)

- the same behaviour family as a single-seat row (exploration mixture over the joint legal set, choice-uniform
reference with keys kept distinct per view, combat temperature). The chosen seat's view becomes the step's sample (its
action index is local to that view); the other views ride along as *sibling rows* of the step:

  actor    Segment.sib_samples / n_sib (rollout.py, ipc.py); value V(s) = mean of the views' value heads (each view
           estimates the same team return; the mean is the lowest-variance shared estimate and no seat's private
           view is privileged)
  learner  each decision's rows form a group; the micro-batches keep a group together (:func:`group_micros`); the
           loss gathers every group's logits into one joint row (:func:`joint_matrix`), so log pi(s, a), the PPO
           ratio, the entropy (of the joint distribution) and the uniform barrier are those of the joint softmax and
           the gradient reaches every seat's logits; the sibling rows train the value head on the same return

Single-seat rows are groups of one: the joint row is the row itself, the math is unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import torch
from torch import Tensor

if TYPE_CHECKING:
    from .tokenize import EncodedBatch

K_SEATS = 4  # group width: at most 4 seats per decision

# ======================================================================== actor


@dataclass(eq=False)
class Siblings:
    enc: Any  # EncodedBatch of the sibling views
    frames: list
    of: list  # sibling row j -> (batch row i, view index v)
    rows: dict  # batch row i -> sibling rows (view order 1..)
    groups: list  # (lo, hi, policy handle)
    samples: list
    logits: np.ndarray | None = None
    value: np.ndarray | None = None
    keys: np.ndarray | None = None
    pot_mask: np.ndarray | None = None


@dataclass
class Counters:
    decisions: int = 0  # multi-seat joint decisions
    views: int = 0  # views in them
    chose_other: int = 0  # the chosen seat was not the first view's
    by_seat: list = field(default_factory=lambda: [0] * K_SEATS)


COUNTERS = Counters()


def launch_siblings(actor: Any, ready: list, enc: "EncodedBatch", kw: dict) -> Siblings | None:
    """Tokenize and launch the non-first views of every co-op frame of the batch (before the batch's own groups)."""
    frames, of = [], []
    for i, env in enumerate(ready):
        views = getattr(env.host, "_rl_views", None)
        if views is not None and len(views) > 1 and env.frame is views[0][1]:
            for v in range(1, len(views)):
                frames.append(views[v][1])
                of.append((i, v))
    if not frames:
        return None
    from .actor import group_ranges
    from .tokenize import CYCLE_BAN_SLOTS
    tok, policy = actor.tok, actor.policy
    senc = tok.encode_batch(frames, sort=True)
    if senc.order is not None:
        order = senc.order.tolist()
        frames = [frames[k] for k in order]
        of = [of[k] for k in order]
    src = np.fromiter((i for i, _ in of), np.int64, len(of))
    senc.history[:] = enc.history[src]
    senc.history[:, -CYCLE_BAN_SLOTS:] = 0  # the cycle bans name rows of the first view's frame
    senc.cond[:] = enc.cond[src]
    if getattr(enc, "ban_cards", None) is not None:
        senc.ensure_ban_cards()[:] = enc.ban_cards[src]
    rows: dict[int, list[int]] = {}
    for j, (i, v) in enumerate(of):
        rows.setdefault(i, []).append(j)
    for i in rows:
        rows[i].sort(key=lambda j: of[j][1])
    n_act = np.fromiter((f.n_actions for f in frames), np.int64, len(frames))
    groups = []
    launch_enc = getattr(policy, "launch_encoded", None)
    samples = senc.samples()
    for lo, hi in group_ranges(tok.bucket_of(senc.n_tokens), actor.cfg.min_group, actor.cfg.max_batch):
        h = (launch_enc(senc, lo, hi, n_act[lo:hi], **kw) if launch_enc is not None
             else policy.launch(samples[lo:hi], n_act[lo:hi], **kw))
        if getattr(h, "rows", None) is not None:
            h.samples = samples[lo:hi]
        groups.append((lo, hi, h))
    return Siblings(senc, frames, of, rows, groups, samples)


def _finish_siblings(policy: Any, J: Siblings) -> None:
    n = len(J.frames)
    a_max = max(f.n_actions for f in J.frames)
    J.logits = np.full((n, a_max), -np.inf, np.float32)
    J.value = np.zeros(n, np.float32)
    for lo, hi, h in J.groups:
        keys, pm = getattr(h, "choice_keys", None), getattr(h, "pot_mask", None)
        o = policy.finish(h)
        assert o.logits is not None, "joint seats need the policy's scores"
        w = min(a_max, o.logits.shape[1])
        J.logits[lo:hi, :w] = o.logits[:, :w]
        J.value[lo:hi] = o.value
        if keys is not None:
            if J.keys is None:
                J.keys = np.full((n, a_max), -1, np.int64)
            J.keys[lo:hi, :w] = keys[:, :w]
        if pm is not None:
            if J.pot_mask is None:
                J.pot_mask = np.zeros((n, a_max), bool)
            J.pot_mask[lo:hi, :w] = pm[:, :w]


def _dense(keys: np.ndarray, base: int) -> tuple[np.ndarray, int]:
    """Choice keys of one view renumbered from ``base`` (sentinels < 0 kept): equal keys stay equal inside the view,
    keys of different views never collide."""
    out = keys.astype(np.int64, copy=True)
    pos = out >= 0
    if pos.any():
        u, inv = np.unique(out[pos], return_inverse=True)
        out[pos] = inv + base
        base += len(u)
    return out, base


def resolve(actor: Any, b: Any, lo: int, hi: int, handle: Any, out: Any, swapped: dict, sibs_of: dict) -> None:
    """Joint (seat, action) sampling for the co-op rows of group ``lo:hi`` of batch ``b`` (``out`` is updated in
    place: action = index in the chosen view, logp = joint log q, value = mean of the views' values, entropy and
    max prob of the joint distribution)."""
    from .rewards import frame_facts
    J: Siblings = b.joint
    policy = actor.policy
    mine = [i for i in range(lo, hi) if i in J.rows]
    if not mine:
        return
    if J.logits is None:
        _finish_siblings(policy, J)
    temps_on = getattr(policy, "combat_temperature", 1.0) != 1.0
    out_logits = out.logits
    keys0 = getattr(handle, "choice_keys", None)
    pm0 = getattr(handle, "pot_mask", None)
    rows = []  # (i, r, env, views, frames, js, ns, L, keys, pot_mask) of every co-op row still to act
    for i in mine:
        r = i - lo
        env = b.envs[i]
        if env.frame is not b.frames[i]:  # reset meanwhile: not acted on
            continue
        js = J.rows[i]
        frames = [b.frames[i]] + [J.frames[j] for j in js]
        ns = [f.n_actions for f in frames]
        L = np.concatenate([out_logits[r, :ns[0]]] + [J.logits[j, :n] for j, n in zip(js, ns[1:])])
        keys = None
        if keys0 is not None:
            assert J.keys is not None
            parts, base = [], 0
            for src, n in zip([keys0[r]] + [J.keys[j] for j in js], ns):
                d, base = _dense(src[:n], base)
                parts.append(d)
            keys = np.concatenate(parts)
        pot_mask = None
        if handle.pot_eps is not None and pm0 is not None and J.pot_mask is not None:
            pot_mask = np.concatenate([pm0[r, :ns[0]]] + [J.pot_mask[j, :n] for j, n in zip(js, ns[1:])])
        rows.append((i, r, env, env.host._rl_views, frames, js, ns, L, keys, pot_mask))
    if not rows:
        return
    # one batched draw for all joint rows (padding: -inf logits = illegal, key -1, potion mask False)
    m, W = len(rows), max(len(x[7]) for x in rows)
    rr = np.array([x[1] for x in rows])
    LL = np.full((m, W), -np.inf, np.float32 if out_logits.dtype == np.float32 else out_logits.dtype)
    KK = np.full((m, W), -1, np.int64) if keys0 is not None else None
    PM = np.zeros((m, W), bool) if rows[0][9] is not None else None
    for q, x in enumerate(rows):
        n = len(x[7])
        LL[q, :n] = x[7]
        if KK is not None:
            KK[q, :n] = x[8]
        if PM is not None:
            PM[q, :n] = x[9]
    eps = None if handle.exploration is None else handle.exploration[rr]
    temps = out.beh_temp[rr] if temps_on and out.beh_temp is not None else None
    pot_eps = handle.pot_eps[rr] if PM is not None else None
    A_, LP_, ENT_, LPA_ = policy._sample_all(LL, eps, KK, temps, handle.rng, None, pot_eps=pot_eps,
                                             pot_mask=PM)
    for q, (i, r, env, views, frames, js, ns, L, _k, _p) in enumerate(rows):
        aj = int(A_[q])
        offs = np.cumsum([0] + ns)
        v = int(np.searchsorted(offs, aj, side="right") - 1)
        local = aj - int(offs[v])
        assert 0 <= local < ns[v]
        out.actions[r] = local
        out.logp[r] = LP_[q]
        out.value[r] = float(np.mean([out.value[r]] + [J.value[j] for j in js]))
        if out.entropy is not None:
            out.entropy[r] = ENT_[q]
        if out.max_prob is not None:
            out.max_prob[r] = float(np.exp(np.where(np.isfinite(L), LPA_[q, :len(L)], -np.inf).max()))
        samples = [b.samples[i]] + [J.samples[j] for j in js]
        env.host._rl_choice = v
        sibs_of[i] = [samples[u] for u in range(len(samples)) if u != v]
        if v != 0:
            swapped[i] = v
            b.frames[i] = frames[v]
            b.samples[i] = samples[v]
            env.frame = frames[v]
        b.facts[i] = frame_facts(frames[v])._replace(n_actions=int(sum(ns)))
        c = COUNTERS
        c.decisions += 1
        c.views += len(ns)
        c.chose_other += v != 0
        c.by_seat[int(views[v][0])] += 1
        if c.decisions % 5000 == 0:
            import sys
            print(f"[jointseat] decisions={c.decisions} views/decision={c.views / c.decisions:.2f} "
                  f"chose_non_first_view={c.chose_other / c.decisions:.3f} by_seat={c.by_seat}", file=sys.stderr,
                  flush=True)


def cycle_break(cycle: Any) -> None:
    """Another seat's view acted on a step the cycle tracker observed through the first view: end its open path."""
    cycle.path.clear()
    cycle.positions.clear()
    cycle.key = None
    cycle.observed = None


# ======================================================================== learner


def joint_matrix(x: Tensor, G: Tensor, fill: Any) -> Tensor:
    """(B, K * A): row b = the rows ``G[b] - 1`` of ``x`` side by side (``G`` 0 = none -> ``fill``)."""
    B, A = x.shape
    K = G.shape[1]
    ar = torch.arange(A, device=x.device)
    valid = (G > 0)[:, :, None].expand(B, K, A)
    pos = (G - 1).clamp_min(0)
    # missing views read a spread of real entries (no hot duplicate index) and are then replaced by ``fill``:
    # index_select's backward is index_add_ (atomic); x[idx] would backward through index_put_(accumulate), a
    # sort-based kernel that took ~20% of the learner's GPU time on the duplicated sentinel index (bench_learner)
    spread = (torch.arange(B, device=x.device)[:, None, None] * A + ar).expand(B, K, A)
    idx = torch.where(valid, pos[:, :, None] * A + ar, spread).reshape(-1)
    g = x.reshape(-1).index_select(0, idx).reshape(B, K * A)
    return g.masked_fill(~valid.reshape(B, K * A), fill)  # scalar fill: no host->device copy (graph capture)


def local_groups(G: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Group columns of rows ``idx`` (global row + 1, 0 = none) as positions in ``idx`` + 1."""
    g = G.astype(np.int64) - 1
    order = np.argsort(idx, kind="stable")
    sidx = idx[order]
    p = np.searchsorted(sidx, g).clip(0, max(len(idx) - 1, 0))
    found = (g >= 0) & (sidx[p] == g) if len(idx) else np.zeros(g.shape, bool)
    assert not ((g >= 0) & ~found).any(), "a group was split across micro-batches"
    return np.where(found, order[p] + 1, 0)


@dataclass(eq=False)
class Groups:
    """The sibling rows of an iteration: rows [0, n) are the decisions, rows [n, n_ext) the siblings."""
    n: int
    G: np.ndarray  # (n_ext, K) global row + 1 of each decision's rows (primary first), 0 = none; zeros for siblings
    owner: np.ndarray  # (n_ext,) the decision of every row
    ptr: np.ndarray  # (n + 1,) CSR of the siblings of each decision
    sib: np.ndarray

    @property
    def any(self) -> bool:
        return len(self.owner) > self.n

    def expand(self, mb: np.ndarray) -> np.ndarray:
        """Decision rows ``mb`` + all their siblings."""
        if not self.any:
            return mb
        mb = np.asarray(mb, np.int64)
        lo, hi = self.ptr[mb], self.ptr[mb + 1]
        cnt = hi - lo
        if not cnt.any():
            return mb
        starts = np.repeat(lo, cnt)
        off = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        return np.concatenate([mb, self.sib[starts + off]])


_PER_STEP_SKIP = {"segment_staleness", "samples"}


def extend_batch(rb: Any, blk: Any, segments: Sequence[Any]) -> tuple[Any, Any, Groups]:
    """Append every segment's sibling rows to the GAE batch ``rb`` (copies of their decision's columns; no policy
    term: n_legal 0; no aux targets) and to the sample block ``blk`` (or ``rb.samples``)."""
    from .tokenize import SampleBlock
    n = len(rb)
    owners, sblocks = [], []
    base = 0
    for s in segments:
        ns = getattr(s, "n_sib", None)
        steps = len(s.actions)
        if ns is not None and int(ns.sum()):
            owners.append(np.repeat(np.arange(base, base + steps), ns.astype(np.int64)))
            sblocks.append(s.sib_samples)
        base += steps
    assert base == n, "segments and batch disagree"
    if not owners:
        G = np.zeros((n, K_SEATS), np.int64)
        G[:, 0] = np.arange(1, n + 1)
        return rb, blk, Groups(n, G, np.arange(n), np.zeros(n + 1, np.int64), np.zeros(0, np.int64))
    own = np.concatenate(owners)
    m = len(own)
    for f in fields(rb):
        if f.name in _PER_STEP_SKIP:
            continue
        x = getattr(rb, f.name)
        if isinstance(x, np.ndarray) and x.ndim >= 1 and len(x) == n:
            setattr(rb, f.name, np.concatenate([x, x[own]]))
    rb.actions[n:] = 0
    rb.n_legal[n:] = 0
    rb.win_mask[n:] = False
    rb.hp_mask[n:] = False
    rb.rewards[n:] = 0
    if blk is not None:
        blk = SampleBlock.concat([blk, *sblocks])
    else:
        rb.samples = list(rb.samples) + [x for sb in sblocks for x in sb]
    order = np.argsort(own, kind="stable")
    sib = n + order
    ptr = np.zeros(n + 1, np.int64)
    np.add.at(ptr, own + 1, 1)
    ptr = np.cumsum(ptr)
    G = np.zeros((n + m, K_SEATS), np.int64)
    G[:n, 0] = np.arange(1, n + 1)
    cnt = ptr[1:] - ptr[:-1]
    assert cnt.max() < K_SEATS, "more than 4 views in a decision"
    for k in range(1, int(cnt.max()) + 1):
        has = np.flatnonzero(cnt >= k)
        G[has, k] = sib[ptr[has] + k - 1] + 1
    owner = np.concatenate([np.arange(n), own])
    return rb, blk, Groups(n, G, owner, ptr, sib)


def group_micros(mb: np.ndarray, buckets: np.ndarray, cfg: Any, groups: Groups) -> list[tuple[int, np.ndarray]]:
    """:func:`spire.trainstep.bucket_micros` that never splits a decision's rows: a group's bucket is the largest of
    its rows', groups stay contiguous and chunks end at group boundaries."""
    from .trainstep import batch_cap, bucket_micros
    if not groups.any:
        return bucket_micros(mb, buckets, cfg)
    mb = np.asarray(mb, np.int64)
    own = groups.owner[mb]
    gmax = np.zeros(len(groups.owner), np.int64)
    np.maximum.at(gmax, own, buckets[mb].astype(np.int64))
    b = gmax[own]
    is_sib = (mb >= groups.n).astype(np.int64)
    order = np.lexsort((mb, is_sib, own, -b))
    idx, bs, ow = mb[order], b[order], own[order]
    out: list[tuple[int, np.ndarray]] = []
    if not len(idx):
        return out
    cuts = np.flatnonzero(np.diff(bs)) + 1
    for lo, hi in zip(np.r_[0, cuts].tolist(), np.r_[cuts, len(idx)].tolist()):
        t = int(bs[lo])
        cap = batch_cap(cfg, t)
        k = -(-(hi - lo) // cap)
        target = -(-(hi - lo) // k)
        gstart = lo + np.r_[0, np.flatnonzero(np.diff(ow[lo:hi])) + 1]
        gend = np.r_[gstart[1:], hi]
        c0 = lo
        for g0, g1 in zip(gstart.tolist(), gend.tolist()):
            if g0 > c0 and g1 - c0 > target:
                out.append((t, idx[c0:g0]))
                c0 = g0
        out.append((t, idx[c0:hi]))
    return out
