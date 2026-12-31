"""Sparse row sums without atomics on shared rows. Opaque custom ops for torch.compile; index arrays (int32) come from the collator (lean.py).
  rsum(src, perm, off, bperm, boff) -> (n, d)  row j = sum of src[perm[off[j]:off[j+1]]]   backward: the same op with the two maps exchanged
  bag(table, perm, off, cperm, coff, cdst) -> (n, d) bf16, row j = sum of table rows       backward: every table row's uses are cut into pieces
      (coff, cdst); one program sums a piece in float32 and adds it once to the float32 gradient
  splin(W, val, col, off, bval, brow, boff, bdst) -> (n, out)  sparse rows times W^T (W = nn.Linear weight), bf16; gradient to W only, by column pieces"""
import torch
from torch import Tensor
try:
    import triton, triton.language as tl
except ImportError:
    triton = None
if triton is not None:
    @triton.jit
    def _sum_k(s_ptr, p_ptr, o_ptr, y_ptr, D: tl.constexpr, W: tl.constexpr):
        j = tl.program_id(0); c = tl.arange(0, W); m = c < D; acc = tl.zeros((W,), tl.float32)
        for r in range(tl.load(o_ptr + j), tl.load(o_ptr + j + 1)):
            acc += tl.load(s_ptr + tl.load(p_ptr + r).to(tl.int64) * D + c, mask=m, other=0.0).to(tl.float32)
        tl.store(y_ptr + j.to(tl.int64) * D + c, acc.to(y_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _piece_k(g_ptr, p_ptr, o_ptr, d_ptr, y_ptr, D: tl.constexpr, W: tl.constexpr):
        j = tl.program_id(0); c = tl.arange(0, W); m = c < D; acc = tl.zeros((W,), tl.float32); a = tl.load(o_ptr + j); b = tl.load(o_ptr + j + 1)
        for r in range(a, b):
            acc += tl.load(g_ptr + tl.load(p_ptr + r).to(tl.int64) * D + c, mask=m, other=0.0).to(tl.float32)
        if b > a: tl.atomic_add(y_ptr + tl.load(d_ptr + j).to(tl.int64) * D + c, acc, mask=m, sem="relaxed")

    @triton.jit
    def _sp_k(v_ptr, c_ptr, o_ptr, w_ptr, y_ptr, D: tl.constexpr, W: tl.constexpr):
        j = tl.program_id(0); c = tl.arange(0, W); m = c < D; acc = tl.zeros((W,), tl.float32)
        for r in range(tl.load(o_ptr + j), tl.load(o_ptr + j + 1)):
            acc += tl.load(v_ptr + r).to(tl.float32) * tl.load(w_ptr + tl.load(c_ptr + r).to(tl.int64) * D + c, mask=m, other=0.0).to(tl.float32)
        tl.store(y_ptr + j.to(tl.int64) * D + c, acc.to(y_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _spb_k(v_ptr, r_ptr, o_ptr, d_ptr, g_ptr, y_ptr, D: tl.constexpr, W: tl.constexpr):
        j = tl.program_id(0); c = tl.arange(0, W); m = c < D; acc = tl.zeros((W,), tl.float32); a = tl.load(o_ptr + j); b = tl.load(o_ptr + j + 1)
        for r in range(a, b):
            acc += tl.load(v_ptr + r).to(tl.float32) * tl.load(g_ptr + tl.load(r_ptr + r).to(tl.int64) * D + c, mask=m, other=0.0).to(tl.float32)
        if b > a: tl.atomic_add(y_ptr + tl.load(d_ptr + j).to(tl.int64) * D + c, acc, mask=m, sem="relaxed")


def _dt(dev):
    """bf16 on the GPU and under CPU autocast; float32 in plain CPU tests"""
    return torch.bfloat16 if dev.type == "cuda" or torch.is_autocast_enabled("cpu") else torch.float32


def _w(d):
    w = 16
    while w < d: w *= 2
    return w


def _cpu(src, perm, off, dt):
    k = (off[1:] - off[:-1]).long(); n = len(k); f = torch.float32 if src.dtype == torch.bfloat16 else src.dtype
    return torch.zeros(n, src.shape[1], dtype=f).index_add_(0, torch.repeat_interleave(torch.arange(n), k), src.index_select(0, perm[:int(off[-1])].long()).to(f)).to(dt)


def _run(src, perm, off, dt):
    if src.device.type != "cuda": return _cpu(src, perm, off, dt)
    n, d = off.shape[0] - 1, src.shape[1]; y = src.new_empty(n, d, dtype=dt); w = _w(d)
    _sum_k[(n,)](src.contiguous(), perm, off, y, D=d, W=w, num_warps=min(4, max(1, w // 64))); return y


@torch.library.custom_op("fv2::rsum", mutates_args=())
def _rsum(src: Tensor, perm: Tensor, off: Tensor, bperm: Tensor, boff: Tensor) -> Tensor: return _run(src, perm, off, src.dtype)


@_rsum.register_fake
def _(src, perm, off, bperm, boff): return src.new_empty(off.shape[0] - 1, src.shape[1])


@torch.library.custom_op("fv2::bag", mutates_args=())
def _bag(table: Tensor, perm: Tensor, off: Tensor, cperm: Tensor, coff: Tensor, cdst: Tensor) -> Tensor: return _run(table, perm, off, _dt(table.device))


@_bag.register_fake
def _(table, perm, off, cperm, coff, cdst): return table.new_empty(off.shape[0] - 1, table.shape[1], dtype=_dt(table.device))


@torch.library.custom_op("fv2::bag_grad", mutates_args=())
def _bag_grad(g: Tensor, cperm: Tensor, coff: Tensor, cdst: Tensor, n: int) -> Tensor:
    d = g.shape[1]
    if g.device.type != "cuda":
        k = (coff[1:] - coff[:-1]).long(); return torch.zeros(n, d).index_add_(0, torch.repeat_interleave(cdst.long(), k), g.index_select(0, cperm[:int(coff[-1])].long()).float())
    y = g.new_zeros(n, d, dtype=torch.float32); w = _w(d)
    _piece_k[(cdst.shape[0],)](g.contiguous(), cperm, coff, cdst, y, D=d, W=w, num_warps=min(4, max(1, w // 64))); return y


@_bag_grad.register_fake
def _(g, cperm, coff, cdst, n): return g.new_empty(n, g.shape[1], dtype=torch.float32)


@torch.library.custom_op("fv2::splin", mutates_args=())
def _splin(W: Tensor, val: Tensor, col: Tensor, off: Tensor, bval: Tensor, brow: Tensor, boff: Tensor, bdst: Tensor) -> Tensor:
    n, d = off.shape[0] - 1, W.shape[0]; dt = _dt(W.device); val = val.view(torch.bfloat16)
    if W.device.type != "cuda":
        a, b = int(off[0]), int(off[-1]); r = torch.repeat_interleave(torch.arange(n), (off[1:] - off[:-1]).long())
        return torch.zeros(n, d).index_add_(0, r, W.float().t().index_select(0, col[a:b].long()) * val[a:b].float()[:, None]).to(dt)
    y = W.new_empty(n, d, dtype=dt); w = _w(d); _sp_k[(n,)](val, col, off, W.t().contiguous().to(torch.bfloat16), y, D=d, W=w, num_warps=min(4, max(1, w // 64))); return y


@_splin.register_fake
def _(W, val, col, off, bval, brow, boff, bdst): return W.new_empty(off.shape[0] - 1, W.shape[0], dtype=_dt(W.device))


@torch.library.custom_op("fv2::splin_grad", mutates_args=())
def _splin_grad(g: Tensor, bval: Tensor, brow: Tensor, boff: Tensor, bdst: Tensor, n: int) -> Tensor:
    d = g.shape[1]; bval = bval.view(torch.bfloat16)
    if g.device.type != "cuda":
        a, b = int(boff[0]), int(boff[-1]); c = torch.repeat_interleave(bdst.long(), (boff[1:] - boff[:-1]).long())
        return torch.zeros(n, d).index_add_(0, c, g.float().index_select(0, brow[a:b].long()) * bval[a:b].float()[:, None]).t().contiguous()
    y = g.new_zeros(n, d, dtype=torch.float32); w = _w(d)
    _spb_k[(bdst.shape[0],)](bval, brow, boff, bdst, g.contiguous(), y, D=d, W=w, num_warps=min(4, max(1, w // 64))); return y.t().contiguous()


@_splin_grad.register_fake
def _(g, bval, brow, boff, bdst, n): return g.new_empty(g.shape[1], n, dtype=torch.float32)


def _splin_s(ctx, inputs, output): ctx.save_for_backward(*inputs[4:]); ctx.n = inputs[0].shape[1]
def _splin_b(ctx, g): return (_splin_grad(g, *ctx.saved_tensors, ctx.n),) + (None,) * 7


_splin.register_autograd(_splin_b, setup_context=_splin_s); splin = _splin


def _save(ctx, inputs, output): ctx.save_for_backward(*inputs[1:]); ctx.n = inputs[0].shape[0]
def _rsum_b(ctx, g): p, o, bp, bo = ctx.saved_tensors; return _rsum(g, bp, bo, p, o), None, None, None, None
def _bag_b(ctx, g): p, o, cp, co, cd = ctx.saved_tensors; return _bag_grad(g, cp, co, cd, ctx.n), None, None, None, None, None


_rsum.register_autograd(_rsum_b, setup_context=_save); _bag.register_autograd(_bag_b, setup_context=_save)
rsum, bag = _rsum, _bag
