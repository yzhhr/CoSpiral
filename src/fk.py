"""Fewer-kernel SpireNet feature extraction (drop-in for fastfeat Extractor / GraphedMultiTrainer).

Inductor-compiles (dynamic shapes, duck-shaping off) every weight-independent extractor piece of
spire.model.CompiledSpireNet, PLUS ironclad_control_v2.extract_features (left eager upstream), and optionally
replaces the 16-step fused Map-DAG DP loop by one Triton kernel per step (fk_triton.py).
Nothing under py is modified: we only build our own CompiledSpireNet wrapper and swap its attributes.

    from fk import FastExtractor, patch_graphed
    ext = FastExtractor(net)                 # same call signature as shared.Extractor: pre = ext(x, flags)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pre = ext(x)
        out = shared.forward_pre(net, x, pre)

    patch_graphed()                          # make graphed.GraphedMultiTrainer build a FastExtractor

Compiled kernels are CUDA-graph capturable (GraphRunner / GraphedMultiTrainer capture them like eager ops).
First use compiles for ~5-10 min (inductor disk cache under /tmp/torchinductor_$USER makes later processes fast).
"""
from __future__ import annotations
import contextlib, functools, os
import torch
import spire.model as SM
from spire.model import FULL_FAST_FLAGS
from shared import Extractor


_ORIG_COMPILE = torch.compile


def _safe(fn, log, **kw):
    """compile chain: dynamic=True -> dynamic=None (automatic dynamic) -> eager.  With a fresh inductor/PGO cache,
    torch 2.11 dynamo fails some pieces with dynamic=True ("sources must not be empty for symbol s51");
    automatic dynamic (static first, then dims that change become dynamic) compiles them."""
    kw = {k: v for k, v in kw.items() if k != "dynamic"}
    chain = [_ORIG_COMPILE(fn, dynamic=True, **kw), _ORIG_COMPILE(fn, dynamic=None, **kw), fn]
    state = {"i": 0}
    name = getattr(fn, "__name__", str(fn))

    def call(*a, **k):
        while True:
            i = state["i"]
            if i == len(chain) - 1:
                return fn(*a, **k)
            try:
                return chain[i](*a, **k)
            except Exception as e:  # noqa: BLE001
                state["i"] = i + 1
                log.append((name, ["dynamic=True", "dynamic=None"][i], repr(e)[:200]))
    call.__name__ = name
    return call


@contextlib.contextmanager
def _compile_chain(log):
    def tc(fn=None, *a, **k):
        if fn is None:
            return lambda f: tc(f, *a, **k)
        if isinstance(fn, torch.nn.Module):  # learned core: not compiled here
            return fn
        return _safe(fn, log, **k)
    torch.compile = tc
    try:
        yield
    finally:
        torch.compile = _ORIG_COMPILE


def fallbacks(ext):
    """pieces that did not end up on dynamic=True: [(name, failed mode, error)]."""
    return ext.compile_failures


class FastExtractor(Extractor):
    """compile: inductor-compile all extractor pieces (default True).
    compile_ic2: also compile ironclad_control_v2 extraction (eager upstream).
    triton_dp: replace the per-step fused/macro/tactical Map-DP step by a Triton kernel.
    core: compile the learned core used by self.c(x) / GraphRunner(self.c): "eager" (default; env FK_CORE) or a
    variant of optimize_core ("core" recommended: ~1.8x runner decisions/s, ~2x train step; not bitwise vs eager)."""

    def __init__(self, net: SM.SpireNet, *, compile: bool = True, compile_ic2: bool = True,
                 triton_dp: bool = bool(int(os.environ.get("FK_TRITON_DP", "1"))),
                 core: str | None = None):
        self.compile_failures: list = []
        if compile:
            SM._configure_dynamo_no_duck()
            import torch._dynamo as dynamo
            dynamo.config.cache_size_limit = max(int(dynamo.config.cache_size_limit), 64)
            with _compile_chain(self.compile_failures):
                self.c = SM.CompiledSpireNet(net)
        else:
            super().__init__(net, compile=False)
        c = self.c
        if compile and compile_ic2 and c._c_ironclad_ctrl2 is not None:
            c._c_ironclad_ctrl2 = _safe(c._c_ironclad_ctrl2, self.compile_failures)
        if compile and c._c_regent_ctrl2 is not None:
            c._c_regent_ctrl2 = _safe(c._c_regent_ctrl2, self.compile_failures)
        if triton_dp:
            import fk_triton
            if c._c_fused_map_step is not None:
                c._c_fused_map_step = fk_triton.fused_map_dp_step
            if c._c_mo1_step is not None:
                c._c_mo1_step = fk_triton.macro_map_dp_step
            if c._c_tact_step is not None:
                c._c_tact_step = fk_triton.tactical_map_dp_step
        core = core or os.environ.get("FK_CORE", "eager")
        if compile and core != "eager":
            optimize_core(self, core, train=False)

    @torch.no_grad()
    def __call__(self, batch, flags=FULL_FAST_FLAGS):
        return self.c._extract_all(batch, flags)


def patch_graphed(core=None, **kw):
    """Make fastfeat/graphed.GraphedMultiTrainer use FastExtractor (call before constructing it).
    core: also compile the student forward of the graphed train step ("core" recommended, ~2x; env FK_CORE_TRAIN;
    default "eager" = unchanged)."""
    import graphed
    graphed.Extractor = lambda net: FastExtractor(net, **kw)
    core = core or os.environ.get("FK_CORE_TRAIN", "eager")
    if core != "eager":
        optimize_core(None, core, train=True)


# --------------------------------------------------------------------------- core / train-step speed options
CORE_VARIANTS = ("eager", "core", "core_static", "core_maxat", "regional")


def _compile_kw(variant):
    if variant == "core":
        return dict(dynamic=True)
    if variant == "core_static":
        return dict(dynamic=False)
    if variant == "core_maxat":
        return dict(dynamic=True, mode="max-autotune-no-cudagraphs")
    raise ValueError(variant)


def optimize_core(ext, variant="core", *, train=False, nets=None):
    """Compile the learned core on top of a FastExtractor (architecture and numerics of the graph unchanged).
    variant: eager | core (torch.compile whole core, dynamic) | core_static (dynamic=False: one graph per padded
    shape) | core_maxat (max-autotune-no-cudagraphs) | regional (compile each transformer Block only).
    train=False: swaps ext.c._c_core (inference: GraphRunner(ext.c) / ext.c(x)).
    train=True:  patches fastfeat/graphed.forward_pre (GraphedMultiTrainer / GraphedStepTrainer) for `nets`.
    Returns a callable that undoes the change."""
    import torch._dynamo as dynamo
    dynamo.config.cache_size_limit = max(int(dynamo.config.cache_size_limit), 64)
    dynamo.config.recompile_limit = max(int(getattr(dynamo.config, "recompile_limit", 64)), 64)
    SM._configure_dynamo_no_duck()
    undo = []
    if variant == "eager":
        return lambda: None
    if variant == "regional":
        blks = [b for n in (nets or [ext.c._orig_mod]) for b in n.blocks]
        for b in blks:
            b.compile(dynamic=True)
            undo.append(lambda b=b: setattr(b, "_compiled_call_impl", None))
    elif not train:
        c = ext.c
        old = c._c_core
        c._c_core = _ORIG_COMPILE(c._core_mod, **_compile_kw(variant))
        undo.append(lambda: setattr(c, "_c_core", old))
    else:
        import graphed
        old = graphed.forward_pre
        fn = _ORIG_COMPILE(lambda net, x, pre, flags=SM.FULL_FAST_FLAGS: net._forward(x, _pre=pre, flags=flags)[0],
                           **_compile_kw(variant))
        graphed.forward_pre = fn
        undo.append(lambda: setattr(graphed, "forward_pre", old))

    def restore():
        for u in undo:
            u()
    return restore


@functools.lru_cache(None)
def _graphed_step_trainer_cls():
    import graphed

    class GraphedStepTrainer(graphed.GraphedMultiTrainer):
        """GraphedMultiTrainer whose CUDA graph also contains grad clipping + the optimizer step (one replay per
        step, zero optimizer launches). Optimizers must be AdamW/Adam(..., capturable=True[, fused=True]); the lr
        becomes a device tensor: change it with set_lr(value) (assigning param_group["lr"] = float would NOT
        reach the captured graph). The capture warm-up's optimizer step is undone (params / state restored)."""

        def __init__(self, nets, opts, **kw):
            for o in opts:
                assert o.defaults.get("capturable"), "GraphedStepTrainer needs optimizers with capturable=True"
                for g in o.param_groups:
                    if not torch.is_tensor(g["lr"]):
                        g["lr"] = torch.tensor(float(g["lr"]), device=next(nets[0].parameters()).device)
            super().__init__(nets, opts, **kw)

        def set_lr(self, lr, i=None):
            for j, o in enumerate(self.opts):
                if i is None or i == j:
                    for g in o.param_groups:
                        g["lr"].fill_(lr)

        def _capture(self, key, x, y, z, valid, inv_n, flags):
            params = [p for ps in self.params for p in ps]
            saved = [p.detach().clone() for p in params]
            st = [(o, {id(p): {k: v.clone() for k, v in o.state[p].items() if torch.is_tensor(v)}
                       for g in o.param_groups for p in g["params"] if p in o.state}) for o in self.opts]
            body = self._body
            opt_real = functools.partial(graphed.GraphedMultiTrainer._opt, self)  # step() may have no-op'd self._opt
            self._body = lambda *a: (lambda r: (opt_real(), r)[1])(body(*a))
            try:
                g = super()._capture(key, x, y, z, valid, inv_n, flags)
            finally:
                self._body = body
            # the warm-up (and capture) did not change anything real: restore params and optimizer state
            with torch.no_grad():
                for p, s in zip(params, saved):
                    p.copy_(s)
                for o, snap in st:
                    for gr in o.param_groups:
                        for p in gr["params"]:
                            if p not in o.state:
                                continue
                            for k, v in o.state[p].items():
                                if torch.is_tensor(v):
                                    v.copy_(snap[id(p)][k]) if id(p) in snap and k in snap[id(p)] else v.zero_()
            return g

        def step(self, x, y, z, n, flags=SM.FULL_FAST_FLAGS):
            opt_fn = self._opt
            key = (graphed.shape_of_batch(x), y.shape[1], z.shape[1], flags)
            in_graph = self.use_graphs and key not in self.eager_keys
            if in_graph:
                self._opt = lambda: None  # the replayed graph steps the optimizer
            try:
                losses = super().step(x, y, z, n, flags)
            finally:
                self._opt = opt_fn
            if in_graph and key in self.eager_keys:  # capture just failed (OOM): this step ran eagerly
                opt_fn()
            return losses

    return GraphedStepTrainer


def __getattr__(name):  # lazy: fastfeat/graphed is importable only with its sys.path set up
    if name == "GraphedStepTrainer":
        return _graphed_step_trainer_cls()
    raise AttributeError(name)
