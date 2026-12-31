"""Packing of the nonzero features on the actor's GPU with few kernels (spire.featrows.encode on CUDA).

An actor's batches are small (about 12 frames), so its cost is the number of kernels, not the data. Per row space:
one generated Triton kernel copies every feature tensor of the space into one dense (rows, columns) block and counts
the nonzeros of each row; after a cumulative sum over the rows in sample order a second kernel writes each row's
entries at their place."""
from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor

_GATHER: dict[Any, Any] = {}


def _p2(n: int) -> int:
    return 1 << max(0, n - 1).bit_length()


def _gather_kernel(sig: tuple[tuple[int, int], ...]) -> Any:
    """Kernel of one signature: per tensor (width, mode); mode 0 absent (zeros), 1 copy, 2 token index -> position + 1."""
    k = _GATHER.get(sig)
    if k is not None:
        return k
    args, body, col = [], [], 0
    for i, (w, mode) in enumerate(sig):
        body.append(f"    c = tl.arange(0, {_p2(w)})[None, :]")
        body.append(f"    m = rm[:, None] & (c < {w})")
        if mode == 0:
            body.append(f"    v = tl.zeros((BLOCK, {_p2(w)}), dtype=tl.float32)")
        else:
            args += [f"x{i}", f"s{i}"]
            body.append(f"    x = tl.load(x{i} + rows[:, None] * s{i} + c, mask=m, other=0)")
            if mode == 2:
                args.append(f"y{i}")
                body.append(f"    ok = tl.load(y{i} + rows, mask=rm, other=0).to(tl.int32)[:, None] != 0")
                body.append("    v = tl.where(ok, (x % T + 1).to(tl.float32), 0.0)")
            else:
                body.append("    v = x.to(tl.float32)")
        body.append(f"    tl.store(out + rows[:, None] * W + {col} + c, v, mask=m)")
        body.append("    n += tl.sum(tl.where(m & (v != 0), 1, 0), axis=1)")
        col += w
    src = ("def gather(out, cnt, R, W, T, " + ", ".join(args) + (", " if args else "") + "BLOCK: tl.constexpr):\n"
           "    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n    rm = rows < R\n"
           "    n = tl.zeros((BLOCK,), dtype=tl.int32)\n" + "\n".join(body) + "\n    tl.store(cnt + rows, n, mask=rm)\n")
    # triton reads the source with inspect: give it a real file
    import hashlib
    import importlib.util
    import os
    import tempfile
    name = "featrows_gather_" + hashlib.sha1(src.encode()).hexdigest()[:12]
    d = tempfile.mkdtemp(prefix="featrows-")
    path = os.path.join(d, name + ".py")
    with open(path, "w") as fh:
        fh.write("import triton\nimport triton.language as tl\n\n\n@triton.jit\n" + src)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    k = _GATHER[sig] = mod.gather
    return k


@triton.jit
def _emit(dense, cnt, off, loc, cid, code, val, W, CAP, WP: tl.constexpr):  # noqa: N803
    """One row: its nonzero columns at off[row], off[row] + 1, ..."""
    r = tl.program_id(0)
    if tl.load(cnt + r) > 0:
        c = tl.arange(0, WP)
        v = tl.load(dense + r * W + c, mask=c < W, other=0.0)
        nz = v != 0
        at = tl.load(off + r) + tl.cumsum(nz.to(tl.int32), 0) - 1
        ok = nz & (at < CAP)
        tl.store(val + at, v, mask=ok)
        tl.store(code + at, (tl.load(cid + c, mask=c < W, other=0) << 20) | tl.load(loc + r), mask=ok)


def gather(dense: Tensor, cnt: Tensor, xs: list[tuple[int, Any, Any]], T: int, block: int = 16) -> None:  # noqa: N803
    """``xs``: (width, tensor or None, valid mask or None) in column order."""
    sig, args = [], []
    for w, x, y in xs:
        if x is None:
            sig.append((w, 0))
            continue
        if x.dim() == 2 and x.shape[1] > 1 and x.stride(1) != 1:
            x = x.contiguous()
        args += [x, x.stride(0)]
        if y is not None:
            args.append(y.contiguous())
        sig.append((w, 1 if y is None else 2))
    R, W = dense.shape  # noqa: N806
    _gather_kernel(tuple(sig))[(-(-R // block),)](dense, cnt, R, W, T, *args, BLOCK=block)


def emit(dense: Tensor, cnt: Tensor, off: Tensor, loc: Tensor, cid: Tensor, code: Tensor, val: Tensor) -> None:
    R, W = dense.shape  # noqa: N806
    _emit[(R,)](dense, cnt, off, loc, cid, code, val, W, code.shape[0], WP=_p2(W))
