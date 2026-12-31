"""CUDA-graphed multi-student distillation step: ONE shared no-grad feature extraction + N students'
forward / loss / backward, all captured in one CUDA graph per padded batch shape. Removes the per-op
Python/launch cost (~25k kernel launches per student forward) that makes eager training CPU-bound.

Exactness: padding a batch to a larger BatchShape leaves every real sample's outputs bit-identical
(spire.tokenize.collate contract, verified in check_graphed.py); padded samples are masked out of the loss.
The loss is train.py's (soft CE on policy + 0.5 * soft CE on value), mean over real samples.

    tr = GraphedMultiTrainer(nets, opts)                       # nets share feature switches
    x, y, z, n = collate_shaped(rows, tok, shape=policy(nat))  # pad to a few fixed shapes (ShapePolicy)
    losses = tr.step(x, y, z, n)                               # list of N device scalars (no host sync)

Optimizer (fused AdamW) and grad clipping run eagerly after the replay (a handful of foreach kernels).
"""
from __future__ import annotations
import numpy as np
import torch
import spire.model as SM
from spire.tokenize import BatchShape
from shared import Extractor, forward_pre


def masked_soft_ce(logits, target_logits, valid):
    """train.soft_ce per row, with padded rows (valid=False) replaced by a finite dummy (no NaN grads)."""
    v = valid.unsqueeze(-1)
    logp = torch.where(v, logits.float(), 0.).log_softmax(-1)
    p = torch.where(v, target_logits.float(), 0.).softmax(-1)
    ce = -(p * logp.masked_fill(p == 0, 0)).sum(-1)
    return torch.where(valid, ce, 0.)


def shape_of_batch(x) -> BatchShape:
    return BatchShape(x["tok_mask"].shape[0], x["tok_mask"].shape[1], x["act_mask"].shape[1],
                      x["kid_mask"].shape[0], x["var_mask"].shape[0], x["edges"].shape[0], x["types"].shape[0])


class ShapePolicy:
    """Few padded shapes: per token bucket, the elementwise max of GraphRunner.pad_shape seen so far ("grow-only");
    pass `table` (dict tokens -> BatchShape, e.g. from a scan of a few dozen batches) to DataLoader workers."""

    def __init__(self, table=None):
        self.table = dict(table or {})

    def __call__(self, nat: BatchShape) -> BatchShape:
        s = SM.GraphRunner.pad_shape(nat)
        g = self.table.get(s.tokens)
        if g is not None and g.fits(s):
            return g
        g = s if g is None else BatchShape(*[int(v) for v in np.maximum(g.astuple(), s.astuple())])
        self.table[s.tokens] = g
        return g


class _G:
    __slots__ = ("graph", "x", "y", "z", "valid", "inv_n", "losses")


class GraphedMultiTrainer:
    def __init__(self, nets, opts, *, clip=1.0, max_graphs=16, graphs=True, verbose=True):
        self.nets, self.opts, self.clip, self.max_graphs, self.use_graphs = nets, opts, clip, max_graphs, graphs
        self.verbose = verbose
        self.eager_keys = set()
        self.ext = Extractor(nets[0])
        self.dev = next(nets[0].parameters()).device
        self.mem_pool = torch.cuda.MemPool()  # kept alive: owner of the graph pool
        self.pool = self.mem_pool.id
        self.stream = torch.cuda.Stream(self.dev)
        self.graphs: dict = {}
        self.params = [[p for p in n.parameters() if p.requires_grad] for n in nets]
        for ps in self.params:  # persistent grads: the graphs hold their addresses
            for p in ps:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)

    # one shared extraction + N forward/backward; returns per-student loss tensors
    def _body(self, x, y, z, valid, inv_n, flags=SM.FULL_FAST_FLAGS):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            pre = self.ext(x, flags)
        losses = []
        for net in self.nets:
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                o = forward_pre(net, x, pre, flags)
            loss = ((masked_soft_ce(o["logits"], y, valid) + 0.5 * masked_soft_ce(o["value_logits"], z, valid))
                    .sum() * inv_n)
            loss.backward()
            losses.append(loss.detach())
        return losses

    def _zero(self):
        for ps in self.params:
            torch._foreach_zero_([p.grad for p in ps])

    def _opt(self):
        for ps, opt in zip(self.params, self.opts):
            if self.clip:
                torch.nn.utils.clip_grad_norm_(ps, self.clip, foreach=True)
            opt.step()

    def _capture(self, key, x, y, z, valid, inv_n, flags):
        g = _G()
        g.x = {k: v.clone() for k, v in x.items()}
        g.y, g.z, g.valid, g.inv_n = y.clone(), z.clone(), valid.clone(), inv_n.clone()
        # warm-up on a side stream (lazy cuBLAS / autocast init), then discard its grads
        self.stream.wait_stream(torch.cuda.current_stream(self.dev))
        # swiglu study: the warm-up forward allocates from the (idle) graph pool instead of a second
        # copy of the activations in the default pool: peak ~P instead of ~2P, so wide trunks need about half the memory
        with torch.cuda.stream(self.stream), torch.cuda.use_mem_pool(self.mem_pool):
            self._body(g.x, g.y, g.z, g.valid, g.inv_n, flags)
        torch.cuda.current_stream(self.dev).wait_stream(self.stream)
        self._zero()
        torch.cuda.synchronize(); torch.cuda.empty_cache()  # return the warm-up's cached blocks before capture
        g.graph = torch.cuda.CUDAGraph()
        g.losses = SM.capture_graph(g.graph, lambda: self._body(g.x, g.y, g.z, g.valid, g.inv_n, flags),
                                    pool=self.pool, stream=self.stream)
        if self.verbose:
            print(f"[graphed] captured {key[0]} flags={tuple(key[3])}: allocated "
                  f"{torch.cuda.memory_allocated() / 2**20:.0f} MiB, reserved {torch.cuda.memory_reserved() / 2**20:.0f} MiB",
                  flush=True)
        if len(self.graphs) >= self.max_graphs:
            self.graphs.pop(next(iter(self.graphs)))
        self.graphs[key] = g
        return g

    def step(self, x, y, z, n, flags=SM.FULL_FAST_FLAGS):
        """x: batch (device tensors) collated with a padded shape; y (B, A), z (B, V) targets (padded rows any
        finite value); n: number of real samples (rows 0..n-1); flags: spire.model.BatchFastFlags of the batch
        (batch_fast_flags_from_encoded; bit-exact skipping of e.g. crystal modules when no CRYSTAL frame). Returns list of N loss tensors (device)."""
        B = x["tok_mask"].shape[0]
        y = y.to(self.dev, non_blocking=True)
        z = z.to(self.dev, non_blocking=True)
        valid = (torch.arange(B, device=self.dev) < n)
        inv_n = torch.full((), 1.0 / n, device=self.dev)
        self._zero()
        g = None
        if not self.use_graphs:
            losses = self._body(x, y, z, valid, inv_n, flags)
        else:
            key = (shape_of_batch(x), y.shape[1], z.shape[1], flags)
            g = self.graphs.get(key)
            if g is None and key not in self.eager_keys:
                try:
                    g = self._capture(key, x, y, z, valid, inv_n, flags)
                except torch.OutOfMemoryError:
                    print(f"[graphed] OOM capturing {key[0]}: this shape runs eagerly", flush=True)
                    self.eager_keys.add(key)
                    torch.cuda.synchronize(); torch.cuda.empty_cache()
                self._zero()
        if self.use_graphs and g is None:
            losses = self._body(x, y, z, valid, inv_n, flags)
        elif self.use_graphs:
            for k, v in x.items():
                g.x[k].copy_(v, non_blocking=True)
            g.y.copy_(y, non_blocking=True); g.z.copy_(z, non_blocking=True)
            g.valid.copy_(valid); g.inv_n.copy_(inv_n)
            g.graph.replay()
            losses = [l.clone() for l in g.losses]
        self._opt()
        return losses
