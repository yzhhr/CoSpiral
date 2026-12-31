"""fused_trunk.FusedTrunk with the residual stream and its gradient in float32: what torch autocast computes (matmul inputs and outputs bf16; sums, norms float32).
Parameters, names and checkpoints are those of FusedTrunk. trunk_cls(net) picks the class from the ONE switch net.front.bf16_res, so learner, distillation and actor cannot differ."""
import torch, triton, triton.language as tl
import fused_trunk as F
from fused_trunk import BF, FusedTrunk, _w, attn_bwd, attn_fwd, glu_bwd, glu_fwd


@triton.jit
def _nf(x_ptr, p_ptr, f_ptr, off_ptr, xo_ptr, h_ptr, B, FS, D: tl.constexpr, W: tl.constexpr, ADD: tl.constexpr, RMS: tl.constexpr):
    s = tl.program_id(0)
    c = tl.arange(0, W); m = c < D
    fm = m & (s < B)
    sc = 1.0 + tl.load(f_ptr + s * FS + c, mask=fm, other=0.0).to(tl.float32)
    sh = tl.load(f_ptr + s * FS + D + c, mask=fm, other=0.0).to(tl.float32)
    for r in range(tl.load(off_ptr + s), tl.load(off_ptr + s + 1)):
        x = tl.load(x_ptr + r * D + c, mask=m, other=0.0).to(tl.float32)
        if ADD:
            x = x + tl.load(p_ptr + r * D + c, mask=m, other=0.0).to(tl.float32)
            tl.store(xo_ptr + r * D + c, x, mask=m)
        if not RMS:
            x = tl.where(m, x - tl.sum(x, axis=0) / D, 0.0)
        h = x * tl.rsqrt(tl.sum(x * x, axis=0) / D + 1e-5)
        tl.store(h_ptr + r * D + c, (h * sc + sh).to(h_ptr.dtype.element_ty), mask=m)


@triton.jit
def _nb(x_ptr, gh_ptr, gx_ptr, gb_ptr, f_ptr, df_ptr, off_ptr, B, FS, D: tl.constexpr, W: tl.constexpr, FIRST: tl.constexpr, RMS: tl.constexpr):
    s = tl.program_id(0)
    c = tl.arange(0, W); m = c < D
    fm = m & (s < B)
    sc = 1.0 + tl.load(f_ptr + s * FS + c, mask=fm, other=0.0).to(tl.float32)
    ds = tl.zeros((W,), dtype=tl.float32); db = tl.zeros((W,), dtype=tl.float32)
    for r in range(tl.load(off_ptr + s), tl.load(off_ptr + s + 1)):
        x = tl.load(x_ptr + r * D + c, mask=m, other=0.0).to(tl.float32)
        g = tl.load(gh_ptr + r * D + c, mask=m, other=0.0).to(tl.float32)
        if not RMS:
            x = tl.where(m, x - tl.sum(x, axis=0) / D, 0.0)
        i = tl.rsqrt(tl.sum(x * x, axis=0) / D + 1e-5)
        h = x * i
        ds += g * h; db += g
        g = g * sc
        o = g - h * (tl.sum(g * h, axis=0) / D)
        if not RMS:
            o = o - tl.sum(g, axis=0) / D
        o = o * i
        if not FIRST:
            o += tl.load(gx_ptr + r * D + c, mask=m, other=0.0)
        tl.store(gx_ptr + r * D + c, o, mask=m)
        tl.store(gb_ptr + r * D + c, o.to(tl.bfloat16), mask=m)  # the input of the next backward matmul
    tl.store(df_ptr + s * FS + c, ds, mask=fm)
    tl.store(df_ptr + s * FS + D + c, db, mask=fm)


def norm_fwd(x, p, film, off, rms, dt=BF):
    N, D = x.shape; h = torch.empty_like(x, dtype=dt); xo = torch.empty_like(x) if p is not None else x
    _nf[(len(off) - 1,)](x, x if p is None else p, film, off, xo, h, film.shape[0], film.stride(0), D=D, W=_w(D), ADD=p is not None, RMS=rms, num_warps=4)
    return xo, h


def norm_bwd(x, gh, gx, gb, film, dfilm, off, rms, first=False):
    _nb[(len(off) - 1,)](x, gh, gx, gb, film, dfilm, off, film.shape[0], film.stride(0), D=x.shape[1], W=_w(x.shape[1]), FIRST=first, RMS=rms, num_warps=4)


class _Fn32(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, film, dn, net, off, T):
        """as fused_trunk._Fn, x (N, d) float32, returns float32"""
        D = x.shape[1]; tape = []; p = None; w = net.cast()
        for i in range(net.n):
            W = w[i]; f = film[:, i * 4 * D:]
            x, h1 = norm_fwd(x, p, f[:, :2 * D], off, net.rms)
            qkv = torch.mm(h1, W["qkv"].t())
            if net.bias: qkv += W["qkv_b"]
            a, aux = attn_fwd(qkv, off, net.h, T, net.att)
            p = torch.mm(a, W["proj"].t())
            if net.bias: p += W["proj_b"]
            x2, h2 = norm_fwd(x, p, f[:, 2 * D:4 * D], off, net.rms)
            gu = torch.mm(h2, W["ff1"].t())
            if net.bias: gu += W["ff1_b"]
            y = glu_fwd(gu)
            p = torch.mm(y, W["ff2"].t())
            if net.bias: p += W["ff2_b"]
            tape.append((x, h1, qkv, a, aux, x2, h2, gu, y)); x = x2
        x, h = norm_fwd(x, p, dn, off, False, torch.float32)
        ctx.tape, ctx.a = tape, (x, film, dn, net, off, T)
        return h

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        x, film, dn, net, off, T = ctx.a; D = x.shape[1]; tape = ctx.tape; ctx.tape = ctx.a = None
        G, w = net.gviews, net.wviews
        gx = torch.empty_like(x); gb = torch.empty_like(x, dtype=BF); dfilm = torch.empty_like(film); ddn = torch.empty_like(dn)
        norm_bwd(x, g, gx, gb, dn, ddn, off, False, True)
        def lin(i, name, gout, inp):
            if name in net.TR: torch.mm(inp.t(), gout, out=G[i][name])
            else: torch.mm(gout.t(), inp, out=G[i][name])
            if net.bias: G[i][name + "_b"].copy_(gout.sum(0, dtype=torch.float32))
            return torch.mm(gout, net.wT[i][name].t() if name in net.BT else w[i][name])
        for i in reversed(range(net.n)):
            x, h1, qkv, a, aux, x2, h2, gu, y = tape.pop(); f = film[:, i * 4 * D:]; df = dfilm[:, i * 4 * D:]
            gh = lin(i, "ff1", glu_bwd(gu, lin(i, "ff2", gb, y)), h2)
            norm_bwd(x2, gh, gx, gb, f[:, 2 * D:4 * D], df[:, 2 * D:4 * D], off, net.rms)
            gh = lin(i, "qkv", attn_bwd(qkv, a, lin(i, "proj", gb, a), aux, off, net.h, T), h1)
            norm_bwd(x, gh, gx, gb, f[:, :2 * D], df[:, :2 * D], off, net.rms)
        net.flat.grad.add_(net.gbf)
        return gx, dfilm, ddn, None, None, None


class FusedTrunk32(FusedTrunk):
    def forward(s, h, off, c, T):
        assert not off.is_floating_point(); off = off.to(torch.int32)
        dn = torch.cat([s.down_norm.weight - 1, s.down_norm.bias])[None].expand(len(c), -1).contiguous()
        o = _Fn32.apply((s.up(h) if s.d else h).float(), s.film(c).float(), dn, s, off, T)
        return h + s.down(o) if s.d else o


def trunk_cls(net):
    """the class for frontv2.fuse. fused_trunk.py with the res argument (two 16-bit planes, no extra copy) if it is there, else the plain float32 version above (also: TRUNK32=plain, the reference for checks).
    The precision is always passed on: the default of the shared file and FUSED_RES must not decide it."""
    import functools, inspect, os
    if "res" in inspect.signature(FusedTrunk.__init__).parameters and os.environ.get("TRUNK32") != "plain": return functools.partial(FusedTrunk, res="bf16" if net.front.bf16_res else "f32")
    return FusedTrunk if net.front.bf16_res else FusedTrunk32
