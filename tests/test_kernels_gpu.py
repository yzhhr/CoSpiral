"""The hand-written trunk kernels against plain PyTorch:  python tests/test_kernels_gpu.py [FOLDER]      (default: src/)

Forward results and gradients of src/fused_trunk.py and src/trunk32.py are compared with the reference below, which is written with ordinary
float32 operations and autograd and shares no code with them. Needs an NVIDIA GPU and Triton; without them the test is SKIPPED.

How the limits were chosen (before the first run on a GPU): the kernels calculate in bf16 (8 significant bits), so they cannot match float32
exactly. The reference is therefore run a second time with every stored intermediate result and its gradient rounded to bf16 (class Round).
What that changes is the error that rounding explains. A kernel may be off by FACTOR times that error plus FLOOR, half a unit in the last
place of bf16. The factor allows for the roundings inside a kernel that Round does not repeat.
An error is the length of the difference divided by the length of the reference. For values with one row per token or per sample it is taken
sample by sample and the worst sample counts, so that a mistake in a short sample cannot hide behind the long ones."""
import sys
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

SRC = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "src"
DEV, BF = "cuda", torch.bfloat16
FACTOR, FLOOR = 3.0, 2.0 ** -9
bad, shown = [], 0


# ---- the reference
class Round(torch.autograd.Function):
    """to bf16 and back, for the value and for its gradient"""
    @staticmethod
    def forward(ctx, x): return x.to(BF).float()
    @staticmethod
    def backward(ctx, g): return g.to(BF).float()


def exact(x): return x


def norm(x, film, sample, rms):
    """x (tokens, D); film (samples, 2 D) = scale - 1 and shift; sample = number of the sample of every token"""
    D = x.shape[1]
    if not rms: x = x - x.mean(1, keepdim=True)
    x = x / (x.square().mean(1, keepdim=True) + 1e-5).sqrt()
    return x * (1 + film[sample, :D]) + film[sample, D:]


def swiglu(gu):
    g, u = gu.chunk(2, 1)
    return F.silu(g) * u


def attention(qkv, lengths, heads):
    out = []
    for x in qkv.split(lengths):
        q, k, v = (y.view(len(x), heads, -1).transpose(0, 1) for y in x.chunk(3, 1))
        out.append(((q @ k.transpose(1, 2) / q.shape[-1] ** .5).softmax(-1) @ v).transpose(0, 1).reshape(len(x), -1))
    return torch.cat(out)


def trunk(P, x, c, lengths, sample, heads, layers, rms, r):
    """P: name -> parameter; r: Round or exact"""
    D = P["down_norm.weight"].numel()
    w = lambda n, y: r(F.linear(y, r(P[n]), P.get(n + "_b")))  # noqa: E731
    outer = lambda n, y: r(F.linear(r(y), r(P[n + ".weight"]), r(P[n + ".bias"])))  # noqa: E731
    h = outer("up", x) if "up.weight" in P else x
    film = outer("film", c).view(len(c), layers, 2, 2 * D)
    for i in range(layers):
        h = h + w(f"{i}.proj", r(attention(w(f"{i}.qkv", r(norm(h, film[:, i, 0], sample, rms))), lengths, heads)))
        h = h + w(f"{i}.ff2", r(swiglu(w(f"{i}.ff1", r(norm(h, film[:, i, 1], sample, rms))))))
    last = torch.cat([P["down_norm.weight"] - 1, P["down_norm.bias"]]).expand(len(c), -1)
    h = r(norm(h, last, sample, False))
    return x + outer("down", h) if "down.weight" in P else h


# ---- comparison
def error(a, b, groups):
    """groups: None = the tensor as a whole, else the number of rows of every sample"""
    a, b = a.detach().float(), b.detach().float()
    if groups is None: return float((a - b).norm() / b.norm())
    row = b.norm() / len(b) ** .5  # a sample whose true result is near zero is measured against an average one
    return max(float((x - y).norm() / torch.maximum(y.norm(), row * len(y) ** .5)) for x, y in zip(a.split(groups), b.split(groups)))


def check(case, name, got, ref, rounded, groups=None):
    global shown
    e, by_rounding = error(got, ref, groups), error(rounded, ref, groups)
    limit = FACTOR * by_rounding + FLOOR
    cos = float(F.cosine_similarity(got.detach().float().flatten(), ref.detach().float().flatten(), 0))
    ok = got.shape == ref.shape and e <= limit  # false for NaN too
    print(f"{'ok  ' if ok else 'FAIL'} {case:34} {name:18} error {e:.5f}  rounding alone {by_rounding:.5f}  limit {limit:.5f}  cosine {cos:.6f}")
    shown += 1
    if not ok: bad.append(f"{case}: {name}")


def zero(case, name, x):
    global shown
    ok = not bool(x.any()); shown += 1
    print(f"{'ok  ' if ok else 'FAIL'} {case:34} {name:18} {'exactly zero' if ok else 'NOT ZERO'}")
    if not ok: bad.append(f"{case}: {name}")


def batch(lengths, filler):
    """offsets of the real samples and of the filler samples behind them, sample number of every real token, real tokens, all tokens"""
    off = torch.tensor([0, *lengths, *filler], device=DEV).cumsum(0).to(torch.int32)
    return off, torch.arange(len(lengths), device=DEV).repeat_interleave(torch.tensor(lengths, device=DEV)), sum(lengths), sum(lengths) + sum(filler)


def both(fn, inputs, g):
    """[(value, gradients)] of the reference, first exact, then rounded"""
    res = []
    for r in (exact, Round.apply):
        leaves = [x.detach().float().requires_grad_() for x in inputs]
        y = fn(r, *leaves); res.append((y, torch.autograd.grad(y, leaves, g.float())))
    return res


def run(test, *a, **k):
    """a crash counts as a failure and does not stop the other cases"""
    try: test(*a, **k)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc(file=sys.stdout); bad.append(f"{test.__name__}{a[1:]}: {type(e).__name__}")


# ---- the parts
def test_norm(FT, T32, D, rms, add, fmt):
    lengths, filler = [5, 1, 17, 40], [9]
    off, sample, n, N = batch(lengths, filler); B = len(lengths)
    x, p, gx = torch.randn(N, D, device=DEV) * 2, torch.randn(N, D, device=DEV).to(BF), torch.randn(N, D, device=DEV)
    gh = torch.randn(N, D, device=DEV).to(BF); gh[n:] = 0; gx[n:] = 0
    film = torch.randn(B, 2 * D, device=DEV) * .3
    case = f"norm {fmt} D={D}{' RMS' if rms else ''}{' +residual' if add else ''}"
    if fmt == "bf16": x, gx = x.to(BF), gx.to(BF)
    # the exact sum x + p, the normed rows, and the gradients of both added up
    def f(r, x_, p_, fi):
        s = x_ + p_ * add
        if fmt == "bf16": s = r(s)
        return torch.cat([s, r(norm(s, fi, sample, rms))], 1)
    ref, rnd = both(f, [x[:n], p[:n], film], torch.cat([gx[:n].float() * add, gh[:n].float()], 1))
    df = torch.empty_like(film)
    if fmt == "plain":  # trunk32.py
        xo, h = T32.norm_fwd(x, p if add else None, film, off, rms)
        go, gb = gx.clone(), torch.empty_like(gh)
        T32.norm_bwd(xo, gh, go, gb, film, df, off, rms, not add)
        check(case, "gradient, bf16", gb[:n], ref[1][0], rnd[1][0].to(BF), lengths)
    else:  # fused_trunk.py: the residual as two 16-bit planes, or in bf16
        fo = int(fmt == "f32")
        xo, h = FT.norm_fwd((x, None), p if add else None, film, off, rms, fo)
        planes = lambda t: t[0].float() if t[1] is None else (((t[0].view(torch.int16).int() << 16) + t[1].int()).view(torch.float32))  # noqa: E731
        g_in = (gx, None) if add else None
        go = planes(FT.norm_bwd(xo, gh, g_in, film, df, off, rms, fo)); xo = planes(xo)
    check(case, "sum", xo[:n], ref[0][:, :D], rnd[0][:, :D], lengths)
    check(case, "output", h[:n], ref[0][:, D:], rnd[0][:, D:], lengths)
    check(case, "gradient of x", go[:n], ref[1][0], rnd[1][0], lengths)
    check(case, "gradient of FiLM", df, ref[1][2], rnd[1][2], [1] * B)
    zero(case, "filler gradient", go[n:])


def test_swiglu(FT, H):
    gu, gy = (torch.randn(61, 2 * H, device=DEV) * 2).to(BF), torch.randn(61, H, device=DEV).to(BF)
    ref, rnd = both(lambda r, a: r(swiglu(a)), [gu], gy)
    rnd = (rnd[0], (rnd[1][0].to(BF),))  # the kernel stores this gradient in bf16
    check(f"SwiGLU H={H}", "output", FT.glu_fwd(gu), ref[0], rnd[0], [1] * 61)
    check(f"SwiGLU H={H}", "gradient", FT.glu_bwd(gu, gy), ref[1][0], rnd[1][0], [1] * 61)


def test_attention(FT, heads, dh, longest, path):
    lengths, D = [7, 1, longest, 23, 2], heads * dh
    off, _, n, _ = batch(lengths, [])
    qkv, g = torch.randn(n, 3 * D, device=DEV).to(BF), torch.randn(n, D, device=DEV).to(BF)
    ref, rnd = both(lambda r, a: r(attention(r(a), lengths, heads)), [qkv], g)
    out, aux = FT.attn_fwd(qkv, off, heads, longest, "triton")
    took = "one block" if aux is None else "blocks" if torch.is_tensor(aux) else "flash"
    case = f"attention {heads}x{dh} T={longest} {took}"
    if took != path: bad.append(f"{case}: expected the path '{path}'")
    d = FT.attn_bwd(qkv, out, g, aux, off, heads, longest)
    check(case, "output", out, ref[0], rnd[0], lengths)
    for i, name in enumerate("qkv"):
        s = slice(i * D, (i + 1) * D); check(case, f"gradient of {name}", d[:, s], ref[1][0][:, s], rnd[1][0][:, s], lengths)


# ---- the whole trunk
def test_trunk(cls, name, lengths, filler, **k):
    net = cls(**k).to(DEV)
    with torch.no_grad():  # scale and shift away from the start values, so that their gradients are tested too
        net.down_norm.weight.add_(torch.randn_like(net.down_norm.weight) * .2); net.down_norm.bias.add_(torch.randn_like(net.down_norm.bias) * .2)
        for i, m, v in net.mats(net.flat):
            if m.endswith("_b"): v.normal_(0, .1)
    net.bind()
    off, sample, n, N = batch(lengths, filler); B = len(lengths)
    x = torch.randn(N, k["d"] or k["dt"], device=DEV).requires_grad_(); c = torch.randn(B, k["dc"], device=DEV)
    with torch.autocast(DEV, dtype=BF): y = net(x, off, c, max(lengths + filler))  # as the learner calls it
    g = torch.randn_like(y); g[n:] = 0
    y.backward(g)
    ours = {f"{i}.{m}": v for i, m, v in net.mats(net.flat.grad)}
    names = {f"{i}.{m}": v for i, m, v in net.mats(net.flat.detach())}
    for q, v in net.named_parameters():
        if q != "flat": names[q], ours[q] = v.detach(), v.grad
    # the reference sees the real samples only: a filler token that touched a weight gradient would show
    f = lambda r, x_, *p: trunk(dict(zip(names, p)), x_, c, lengths, sample, k["h"], k["n"], k["rms"], r)  # noqa: E731
    ref, rnd = both(f, [x[:n], *names.values()], g[:n])
    check(name, "output", y[:n], ref[0], rnd[0], lengths)
    check(name, "gradient of x", x.grad[:n], ref[1][0], rnd[1][0], lengths)
    zero(name, "filler gradient", x.grad[n:])
    for j, q in enumerate(names, 1): check(name, q, ours[q], ref[1][j], rnd[1][j])


def main():
    why = None if torch.cuda.is_available() else "no CUDA GPU"
    try: import triton  # noqa: F401
    except ImportError: why = why or "Triton is not installed"
    if why:
        print(f"SKIPPED: {why}. The kernels were NOT tested."); return 0
    sys.path.insert(0, str(SRC))
    import fused_trunk as FT
    import trunk32 as T32
    torch.manual_seed(0)
    for D, rms in ((512, False), (48, False), (48, True)):  # 48: not a power of two
        for add in (False, True):
            for fmt in ("f32", "bf16", "plain"): run(test_norm, FT, T32, D, rms, add, fmt)
    run(test_swiglu, FT, 1344); run(test_swiglu, FT, 80)
    for heads, dh in ((8, 64), (3, 16)):
        for longest, path in ((40, "one block"), (100, "one block"), (128, "one block"), (129, "blocks"), (192, "blocks"), (193, "flash"), (300, "flash")):
            run(test_attention, FT, heads, dh, longest, path)
    released = dict(d=0, dt=512, h=8, hid=1344, n=4, dc=64, bias=False, rms=False)
    small = dict(d=32, dt=48, h=3, hid=80, n=2, dc=16, bias=True, rms=True)
    for shape, k, lengths in (("released shape", released, [60, 1, 128, 97]), ("released shape, long", released, [150, 1, 30]), ("small", small, [11, 1, 200, 40])):
        for what, cls, more in (("", FT.FusedTrunk, dict(res="f32")), (" bf16", FT.FusedTrunk, dict(res="bf16")), (" trunk32", T32.FusedTrunk32, {})):
            run(test_trunk, cls, shape + what, lengths, [64, 1], **k, **more)
    print(f"\n{shown} comparisons,", "all good" if not bad else f"{len(bad)} FAILED: " + "; ".join(bad))
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
