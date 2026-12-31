"""SwiGLU trunk on flat tokens with fused Triton kernels and a hand-written backward (no torch.compile needed).
A "sample" is one packed sequence with its own cond row (a team frame today, a seat view under partial observation).
Tokens of a sample are contiguous; off (S+1,) int32 = sample offsets, S = B real samples + E filler sequences that cover the
capacity tail (their FiLM is zero and their gradient is zero, so tail rows never touch a weight gradient).
Matmuls: cuBLAS bf16; the rest: 3 kernel pairs
  norm: x' = x + p (residual x: float32 by default, see FusedTrunk.res); h = LN(x') * (1 + s) + b           | gx += J^T gh, FiLM gradient summed per sample
  glu: y = silu(g) * u                                 | both gate gradients in one pass from the saved matmul output
  attn: packed attention per (sample, head)             | q/k/v gradient written into one (N, 3d) tensor"""
import os
import torch, torch.nn as nn, triton, triton.language as tl
BF = torch.bfloat16


# residual formats: 0 = bf16; 1 = float32 kept as two 16-bit planes (hi = the value rounded to bf16, lo = the exact rest); 2 = plain float32.
# The hi plane is what a bf16 matmul or the backward's norm reads, so float32 needs no cast launch and no extra copy.
@triton.jit
def _ld(hi, lo, q, m, F: tl.constexpr):
    x = tl.load(hi + q, mask=m, other=0.0)
    if F == 1:
        b = (x.to(tl.int16, bitcast=True).to(tl.int32) << 16) + tl.load(lo + q, mask=m, other=0).to(tl.int32)
        return b.to(tl.float32, bitcast=True)
    else:
        return x.to(tl.float32)


@triton.jit
def _st(hi, lo, q, x, m, F: tl.constexpr):
    if F == 1:
        b = tl.where(x != x, 0x7FC00000, x.to(tl.int32, bitcast=True))  # NaN must survive the rounding below
        t = (b + 0x8000) >> 16
        tl.store(hi + q, t.to(tl.int16).to(tl.bfloat16, bitcast=True), mask=m)
        tl.store(lo + q, (b - (t << 16)).to(tl.int16), mask=m)
    else:
        tl.store(hi + q, x.to(hi.dtype.element_ty), mask=m)


@triton.jit
def _norm_fwd(x_ptr, xl_ptr, p_ptr, f_ptr, off_ptr, xo_ptr, xol_ptr, h_ptr, B, FS, D: tl.constexpr, W: tl.constexpr, ADD: tl.constexpr, RMS: tl.constexpr, FI: tl.constexpr, FO: tl.constexpr):
    s = tl.program_id(0)
    c = tl.arange(0, W); m = c < D
    fm = m & (s < B)
    sc = 1.0 + tl.load(f_ptr + s * FS + c, mask=fm, other=0.0).to(tl.float32)
    sh = tl.load(f_ptr + s * FS + D + c, mask=fm, other=0.0).to(tl.float32)
    for r in range(tl.load(off_ptr + s), tl.load(off_ptr + s + 1)):
        x = _ld(x_ptr, xl_ptr, r * D + c, m, FI)
        if ADD:
            x = x + tl.load(p_ptr + r * D + c, mask=m, other=0.0).to(tl.float32)
            if FO == 0:
                x = x.to(tl.bfloat16).to(tl.float32)
            _st(xo_ptr, xol_ptr, r * D + c, x, m, FO)
        if not RMS:
            x = tl.where(m, x - tl.sum(x, axis=0) / D, 0.0)
        h = x * tl.rsqrt(tl.sum(x * x, axis=0) / D + 1e-5)
        tl.store(h_ptr + r * D + c, (h * sc + sh).to(tl.bfloat16), mask=m)


@triton.jit
def _norm_bwd(x_ptr, xl_ptr, gh_ptr, gx_ptr, gxl_ptr, go_ptr, gol_ptr, f_ptr, df_ptr, off_ptr, B, FS, D: tl.constexpr, W: tl.constexpr, RMS: tl.constexpr, ADD: tl.constexpr, FI: tl.constexpr, FO: tl.constexpr, FX: tl.constexpr):
    """x: format FX (0 also reads just the hi plane). go = gx (format FI, zero when not ADD) + J^T gh, stored in format FO."""
    s = tl.program_id(0)
    c = tl.arange(0, W); m = c < D
    fm = m & (s < B)
    sc = 1.0 + tl.load(f_ptr + s * FS + c, mask=fm, other=0.0).to(tl.float32)
    ds = tl.zeros((W,), dtype=tl.float32); db = tl.zeros((W,), dtype=tl.float32)
    for r in range(tl.load(off_ptr + s), tl.load(off_ptr + s + 1)):
        x = _ld(x_ptr, xl_ptr, r * D + c, m, FX)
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
        if ADD:
            o = o + _ld(gx_ptr, gxl_ptr, r * D + c, m, FI)
        _st(go_ptr, gol_ptr, r * D + c, o, m, FO)
    tl.store(df_ptr + s * FS + c, ds, mask=fm)
    tl.store(df_ptr + s * FS + D + c, db, mask=fm)


@triton.jit
def _glu_fwd(gu_ptr, y_ptr, N, H: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
    r = (tl.program_id(0) * R + tl.arange(0, R))[:, None]; c = (tl.program_id(1) * C + tl.arange(0, C))[None, :]
    m = (r < N) & (c < H)
    g = tl.load(gu_ptr + r * 2 * H + c, mask=m, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + r * 2 * H + H + c, mask=m, other=0.0).to(tl.float32)
    tl.store(y_ptr + r * H + c, (g * tl.sigmoid(g) * u).to(tl.bfloat16), mask=m)


@triton.jit
def _glu_bwd(gu_ptr, gy_ptr, d_ptr, N, H: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
    r = (tl.program_id(0) * R + tl.arange(0, R))[:, None]; c = (tl.program_id(1) * C + tl.arange(0, C))[None, :]
    m = (r < N) & (c < H)
    g = tl.load(gu_ptr + r * 2 * H + c, mask=m, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + r * 2 * H + H + c, mask=m, other=0.0).to(tl.float32)
    y = tl.load(gy_ptr + r * H + c, mask=m, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    tl.store(d_ptr + r * 2 * H + c, (y * u * s * (1.0 + g * (1.0 - s))).to(tl.bfloat16), mask=m)
    tl.store(d_ptr + r * 2 * H + H + c, (y * g * s).to(tl.bfloat16), mask=m)


@triton.jit
def _attn(qkv_ptr, o_ptr, do_ptr, dqkv_ptr, off_ptr, scale, D: tl.constexpr, DH: tl.constexpr, T: tl.constexpr, BWD: tl.constexpr):
    s = tl.program_id(0); hd = tl.program_id(1) * DH
    lo = tl.load(off_ptr + s); n = tl.load(off_ptr + s + 1) - lo
    if n <= 0:
        return
    t = tl.arange(0, T); c = tl.arange(0, DH)
    m = (t < n)[:, None]
    p3 = (lo + t)[:, None] * 3 * D + hd + c[None, :]
    q = tl.load(qkv_ptr + p3, mask=m, other=0.0)
    k = tl.load(qkv_ptr + p3 + D, mask=m, other=0.0)
    v = tl.load(qkv_ptr + p3 + 2 * D, mask=m, other=0.0)
    a = tl.dot(q, tl.trans(k)) * scale
    a = tl.where((t < n)[None, :], a, -1e30)
    a = tl.exp(a - tl.max(a, axis=1)[:, None])
    a = a / tl.sum(a, axis=1)[:, None]
    po = (lo + t)[:, None] * D + hd + c[None, :]
    if not BWD:
        o = tl.dot(a.to(tl.bfloat16), v)
        tl.store(o_ptr + po, o.to(tl.bfloat16), mask=m)
    else:
        do = tl.load(do_ptr + po, mask=m, other=0.0)
        dv = tl.dot(tl.trans(a.to(tl.bfloat16)), do)
        tl.store(dqkv_ptr + p3 + 2 * D, dv.to(tl.bfloat16), mask=m)
        da = tl.dot(do, tl.trans(v))
        da = (a * (da - tl.sum(a * da, axis=1)[:, None]) * scale).to(tl.bfloat16)
        tl.store(dqkv_ptr + p3, tl.dot(da, k).to(tl.bfloat16), mask=m)
        tl.store(dqkv_ptr + p3 + D, tl.dot(tl.trans(da), q).to(tl.bfloat16), mask=m)


@triton.jit
def _attn_blk_fwd(qkv_ptr, o_ptr, lse_ptr, off_ptr, scale, H, D: tl.constexpr, DH: tl.constexpr, T: tl.constexpr):
    """longer samples: T x T blocks, running softmax over the key blocks; saves the log normalizer per (token, head)."""
    s = tl.program_id(0); h = tl.program_id(1); hd = h * DH
    lo = tl.load(off_ptr + s); n = tl.load(off_ptr + s + 1) - lo
    t = tl.arange(0, T); c = tl.arange(0, DH)
    for i in range(0, n, T):
        mi = (i + t < n)[:, None]
        q = tl.load(qkv_ptr + (lo + i + t)[:, None] * 3 * D + hd + c[None, :], mask=mi, other=0.0)
        m = tl.full((T,), -1e30, tl.float32); l = tl.zeros((T,), tl.float32); acc = tl.zeros((T, DH), tl.float32)
        for j in range(0, n, T):
            mj = (j + t < n)[:, None]; p = (lo + j + t)[:, None] * 3 * D + hd + c[None, :]
            k = tl.load(qkv_ptr + p + D, mask=mj, other=0.0); v = tl.load(qkv_ptr + p + 2 * D, mask=mj, other=0.0)
            a = tl.where((j + t < n)[None, :], tl.dot(q, tl.trans(k)) * scale, -1e30)
            m2 = tl.maximum(m, tl.max(a, axis=1)); r = tl.exp(m - m2)
            a = tl.exp(a - m2[:, None])
            l = l * r + tl.sum(a, axis=1)
            acc = acc * r[:, None] + tl.dot(a.to(tl.bfloat16), v)
            m = m2
        tl.store(o_ptr + (lo + i + t)[:, None] * D + hd + c[None, :], (acc / l[:, None]).to(tl.bfloat16), mask=mi)
        tl.store(lse_ptr + (lo + i + t) * H + h, m + tl.log(l), mask=i + t < n)


@triton.jit
def _attn_blk_bwd(qkv_ptr, o_ptr, do_ptr, dqkv_ptr, lse_ptr, off_ptr, scale, H, D: tl.constexpr, DH: tl.constexpr, T: tl.constexpr):
    """sum_j a_ij (dO_i. V_j) = dO_i. O_i, so a key block needs only the saved normalizer and output."""
    s = tl.program_id(0); h = tl.program_id(1); hd = h * DH
    lo = tl.load(off_ptr + s); n = tl.load(off_ptr + s + 1) - lo
    t = tl.arange(0, T); c = tl.arange(0, DH)
    for i in range(0, n, T):
        mi = (i + t < n)[:, None]; pi = (lo + i + t)[:, None] * 3 * D + hd + c[None, :]; po = (lo + i + t)[:, None] * D + hd + c[None, :]
        q = tl.load(qkv_ptr + pi, mask=mi, other=0.0); do = tl.load(do_ptr + po, mask=mi, other=0.0)
        e = tl.sum(do.to(tl.float32) * tl.load(o_ptr + po, mask=mi, other=0.0).to(tl.float32), axis=1)[:, None]
        lse = tl.load(lse_ptr + (lo + i + t) * H + h, mask=i + t < n, other=0.0)[:, None]
        dq = tl.zeros((T, DH), tl.float32)
        for j in range(0, n, T):
            mj = (j + t < n)[:, None]; p = (lo + j + t)[:, None] * 3 * D + hd + c[None, :]
            k = tl.load(qkv_ptr + p + D, mask=mj, other=0.0); v = tl.load(qkv_ptr + p + 2 * D, mask=mj, other=0.0)
            a = tl.where(mi & (j + t < n)[None, :], tl.exp(tl.dot(q, tl.trans(k)) * scale - lse), 0.0)
            dv = tl.dot(tl.trans(a.to(tl.bfloat16)), do)
            a = (a * (tl.dot(do, tl.trans(v)) - e) * scale).to(tl.bfloat16)
            dq += tl.dot(a, k)
            dk = tl.dot(tl.trans(a), q)
            if i > 0:  # this program alone owns the sample's rows of this head: plain read-add-write
                dk += tl.load(dqkv_ptr + p + D, mask=mj, other=0.0).to(tl.float32)
                dv += tl.load(dqkv_ptr + p + 2 * D, mask=mj, other=0.0).to(tl.float32)
            tl.store(dqkv_ptr + p + D, dk.to(tl.bfloat16), mask=mj); tl.store(dqkv_ptr + p + 2 * D, dv.to(tl.bfloat16), mask=mj)
        tl.store(dqkv_ptr + pi, dq.to(tl.bfloat16), mask=mi)


NW = [4, 4]  # warps of the norm kernels
BLK = 64  # block of the long-sample kernels
def _w(d):
    w = 1
    while w < d: w *= 2
    return w


def _fmt(x): return 1 if x[1] is not None else 2 if x[0].dtype == torch.float32 else 0
def _lo(x): return x[0] if x[1] is None else x[1]
def _new(like, f):
    """residual-shaped pair (hi, lo) in format f"""
    N, D = like.shape; return like.new_empty(N, D, dtype=torch.float32 if f == 2 else BF), like.new_empty(N, D, dtype=torch.int16) if f == 1 else None


def norm_fwd(x, p, film, off, rms, fo=0):
    """x = (hi, lo) pair; returns x + p in format fo, and the normed bf16 rows"""
    N, D = x[0].shape; h = x[0].new_empty(N, D, dtype=BF); xo = x if p is None else _new(h, fo)
    _norm_fwd[(len(off) - 1,)](x[0], _lo(x), h if p is None else p, film, off, xo[0], _lo(xo), h, film.shape[0], film.stride(0), D=D, W=_w(D), ADD=p is not None, RMS=rms, FI=_fmt(x), FO=_fmt(xo), num_warps=NW[0])
    return xo, h


def norm_bwd(x, gh, gx, film, dfilm, off, rms, fo=0):
    """x, gx = (hi, lo); gx None (zero); returns the new pair in format fo. The same format is updated in place."""
    go = gx if gx is not None and _fmt(gx) == fo else _new(gh, fo); g = go if gx is None else gx
    _norm_bwd[(len(off) - 1,)](x[0], _lo(x), gh, g[0], _lo(g), go[0], _lo(go), film, dfilm, off, film.shape[0], film.stride(0), D=gh.shape[1], W=_w(gh.shape[1]), RMS=rms, ADD=gx is not None, FI=_fmt(g), FO=fo, FX=_fmt(x), num_warps=NW[1])
    return go


def glu_fwd(gu):
    N, H = gu.shape[0], gu.shape[1] // 2; y = gu.new_empty(N, H)
    _glu_fwd[(N, 1)](gu, y, N, H=H, R=1, C=_w(H), num_warps=8); return y


def glu_bwd(gu, gy):
    N, H = gy.shape; d = torch.empty_like(gu)
    _glu_bwd[((N + 3) // 4, 1)](gu, gy, d, N, H=H, R=4, C=_w(H), num_warps=8); return d


def attn_fwd(qkv, off, h, T, kind):
    N, D = qkv.shape[0], qkv.shape[1] // 3
    if kind == "triton" and T <= 128:
        o = qkv.new_empty(N, D); tb = max(16, _w(T))
        _attn[(len(off) - 1, h)](qkv, o, o, o, off, (D // h) ** -.5, D=D, DH=D // h, T=tb, BWD=False, num_warps=4 if tb <= 64 else 8)
        return o, None
    if kind == "triton" and T <= 192:  # above that flash is as fast or faster (attn_long.py)
        o = qkv.new_empty(N, D); lse = torch.empty(N, h, device=qkv.device)
        _attn_blk_fwd[(len(off) - 1, h)](qkv, o, lse, off, (D // h) ** -.5, h, D=D, DH=D // h, T=BLK, num_warps=4 if BLK <= 64 else 8)
        return o, lse
    q, k, v = qkv.view(N, 3, h, D // h).unbind(1)
    r = torch.ops.aten._flash_attention_forward(q, k, v, off, off, T, T, 0.0, False, False)
    return r[0].reshape(N, D), r[1:4]


def attn_bwd(qkv, o, g, aux, off, h, T):
    N, D = o.shape; dh = D // h
    if aux is None:
        d = torch.empty_like(qkv); tb = max(16, _w(T))
        _attn[(len(off) - 1, h)](qkv, o, g, d, off, dh ** -.5, D=D, DH=dh, T=tb, BWD=True, num_warps=4 if tb <= 64 else 8)
        return d
    if torch.is_tensor(aux):
        d = torch.empty_like(qkv)
        _attn_blk_bwd[(len(off) - 1, h)](qkv, o, g, d, aux, off, dh ** -.5, h, D=D, DH=dh, T=BLK, num_warps=4 if BLK <= 64 else 8)
        return d
    q, k, v = qkv.view(N, 3, h, dh).unbind(1)
    return torch.stack(torch.ops.aten._flash_attention_backward(g.view(N, h, dh), q, k, v, o.view(N, h, dh), aux[0], off, off, T, T, 0.0, False, aux[1], aux[2]), 1).view(N, 3 * D)


class _Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, film, dn, net, off, T):
        """x (N, d) bf16, or float32 when the residual is float32; film (B, n*4*d) fp32; dn (B, 2d) = final LayerNorm (weight-1, bias) as FiLM."""
        D = x.shape[1]; tape = []; p = None; w = net.cast(); fx = int(net.res != "bf16"); x = (x, None)
        keep = (lambda t: t) if net.exact else (lambda t: (t[0], None))  # what the backward's norms read: float32 x, or x rounded to bf16
        for i in range(net.n):
            W = w[i]; f = film[:, i * 4 * D:]
            x, h1 = norm_fwd(x, p, f[:, :2 * D], off, net.rms, fx)
            qkv = torch.mm(h1, W["qkv"].t())
            if net.bias: qkv += W["qkv_b"]
            a, aux = attn_fwd(qkv, off, net.h, T, net.att)
            p = torch.mm(a, W["proj"].t())
            if net.bias: p += W["proj_b"]
            x2, h2 = norm_fwd(x, p, f[:, 2 * D:4 * D], off, net.rms, fx)
            gu = torch.mm(h2, W["ff1"].t())
            if net.bias: gu += W["ff1_b"]
            y = glu_fwd(gu)
            p = torch.mm(y, W["ff2"].t())
            if net.bias: p += W["ff2_b"]
            tape.append((keep(x), h1, qkv, a, aux, keep(x2), h2, gu, y)); x = x2
        x, h = norm_fwd(x, p, dn, off, False, fx)
        ctx.tape, ctx.a = tape, (keep(x), film, dn, net, off, T)  # intermediates only: no reference cycle with the output
        return h

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        x, film, dn, net, off, T = ctx.a; D = x[0].shape[1]; tape = ctx.tape; ctx.tape = ctx.a = None
        G, w = net.gviews, net.wviews
        fx = int(net.res == "f32"); dfilm = torch.empty_like(film); ddn = torch.empty_like(dn)
        gx = norm_bwd(x, g.to(BF), None, dn, ddn, off, False, fx)
        def lin(i, name, gout, inp):
            if name in net.TR: torch.mm(inp.t(), gout, out=G[i][name])
            else: torch.mm(gout.t(), inp, out=G[i][name])
            if net.bias: G[i][name + "_b"].copy_(gout.sum(0, dtype=torch.float32))
            return torch.mm(gout, net.wT[i][name].t() if name in net.BT else w[i][name])
        for i in reversed(range(net.n)):
            x, h1, qkv, a, aux, x2, h2, gu, y = tape.pop(); f = film[:, i * 4 * D:]; df = dfilm[:, i * 4 * D:]
            gh = lin(i, "ff1", glu_bwd(gu, lin(i, "ff2", gx[0], y)), h2)
            gx = norm_bwd(x2, gh, gx, f[:, 2 * D:4 * D], df[:, 2 * D:4 * D], off, net.rms, fx)
            gh = lin(i, "qkv", attn_bwd(qkv, a, lin(i, "proj", gx[0], a), aux, off, net.h, T), h1)
            gx = norm_bwd(x, gh, gx, f[:, :2 * D], df[:, :2 * D], off, net.rms, 2 if net.res != "bf16" and i == 0 else fx)  # the front end gets plain float32
        net.flat.grad.add_(net.gbf)  # the CURRENT .grad: the learner and its replicas point it at their own buffers; one accumulation for every trunk matrix
        return gx[0], dfilm, ddn, None, None, None


class FusedTrunk(nn.Module):
    NAMES = ("qkv", "proj", "ff1", "ff2")
    TR = ("qkv", "ff1", "ff2")  # parameter and gradient stored as (in, out): x.t() @ g is the faster gradient matmul
    BT = ("qkv", "ff1")  # backward g @ W uses the (in, out) copy, forward x @ W.t() the (out, in) copy

    def __init__(s, d=192, dt=512, h=8, hid=1344, n=4, dc=64, bias=True, rms=False, att="triton", res=None, exact=None):
        super().__init__()
        s.h, s.n, s.dt, s.bias, s.rms, s.att = h, n, dt, bias, rms, att
        s.exact = os.environ.get("FUSED_EXACT", "0") == "1" if exact is None else exact
        s.res = res or os.environ.get("FUSED_RES", "f32"); assert s.res in ("f32", "mid", "bf16")  # residual stream: float32 / float32 forward with a bf16 gradient / bf16
        # d = 0: the front end already projects to dt; returns the normed (N, dt) states, no up/down projection
        s.d, s.down_norm = d, nn.LayerNorm(dt)
        if d: s.up, s.down = nn.Linear(d, dt), nn.Linear(dt, d)
        s.film = nn.Linear(dc, n * 4 * dt)
        sh = dict(qkv=(3 * dt, dt), proj=(dt, dt), ff1=(2 * hid, dt), ff2=(dt, hid)); s.shapes = []
        for i in range(n):
            for k in s.NAMES:
                s.shapes.append((i, k, sh[k][::-1] if k in s.TR else sh[k]))
                if bias: s.shapes.append((i, k + "_b", sh[k][:1]))
        n_el = sum(torch.Size(q).numel() for *_, q in s.shapes)
        # all matrices: 2-D, so the learner's rule "ndim < 2 = no weight decay" keeps treating them as matrices
        s.flat = nn.Parameter(torch.empty(n_el) if bias else torch.empty(1, n_el))
        with torch.no_grad():
            for i, k, v in s.mats(s.flat): v.zero_() if k.endswith("_b") else nn.init.kaiming_uniform_(v, a=5 ** .5)

    def views(s, t):
        o = 0; t = t.view(-1)
        for i, k, q in s.shapes:
            n = torch.Size(q).numel(); yield i, k, t[o:o + n].view(q); o += n

    def mats(s, t):
        """views in nn.Linear layout (out, in)."""
        for i, k, v in s.views(t): yield i, k, v.t() if k in s.TR else v

    def bind(s):
        """allocate the bf16 mirrors, and the flat gradient if there is none (after .cuda(); redone on every .to())."""
        if s.flat.grad is None: s.flat.grad = torch.zeros_like(s.flat)
        s.gbf, s.wbf = (torch.zeros_like(s.flat, dtype=BF) for _ in range(2)); s.gviews, s.wT, s.wviews = ([{} for _ in range(s.n)] for _ in range(3))
        for t, o in ((s.gbf, s.gviews), (s.wbf, s.wT)):
            for i, k, v in s.views(t): o[i][k] = v
        for i, k, v in s.mats(s.wbf): s.wviews[i][k] = v.contiguous() if k in s.TR else v
        s.cast(True); return s

    def _apply(s, fn, *a, **k):  # .to(device) of a copied model (learner replicas): plain tensors do not move by themselves
        super()._apply(fn, *a, **k)
        return s.bind() if hasattr(s, "wbf") else s

    def cast(s, force=False):  # needed once per optimizer step; the bench pays it every micro-batch
        if force or not getattr(s, 'skip_cast', False):
            s.wbf.copy_(s.flat.detach())
            for i in range(s.n):
                for k in s.TR: s.wviews[i][k].copy_(s.wT[i][k].t())
        return s.wviews

    def load(s, sd):
        """from a TrunkExt / FlatTrunk state dict."""
        with torch.no_grad():
            for k in ("up", "down", "down_norm"): getattr(s, k).load_state_dict({q: sd[f"{k}.{q}"] for q in ("weight", "bias")})
            for q in ("weight", "bias"): getattr(s.film, q).copy_(torch.cat([sd[f"full.{i}.film.{q}"] for i in range(s.n)]))
            for i, k, v in s.mats(s.flat): v.copy_(sd[f"full.{i}.{k[:-2]}.bias" if k.endswith("_b") else f"full.{i}.{k}.weight"])
        return s

    def grads(s):
        g = {f"{k}.{q}": getattr(getattr(s, k), q).grad for k in ("up", "down", "down_norm") for q in ("weight", "bias")}
        for q in ("weight", "bias"):
            for i, v in enumerate(getattr(s.film, q).grad.chunk(s.n)): g[f"full.{i}.film.{q}"] = v
        for i, k, v in s.mats(s.flat.grad): g[f"full.{i}.{k[:-2]}.bias" if k.endswith("_b") else f"full.{i}.{k}.weight"] = v
        return g

    def forward(s, h, off, c, T):
        assert not off.is_floating_point(); off = off.to(torch.int32)  # flash's packed kernels accept int32 only
        dn = torch.cat([s.down_norm.weight - 1, s.down_norm.bias])[None].expand(len(c), -1).contiguous()
        o = _Fn.apply((s.up(h) if s.d else h).to(BF if s.res == "bf16" else torch.float32), s.film(c).float(), dn, s, off, T)
        return h + s.down(o) if s.d else o
