"""Triton Map-DAG DP step: one kernel per relaxation step (vs ~5 inductor / ~64 eager kernels).

Pull formulation: edges are sorted once per extraction by destination row (eu) into a CSR (no host sync), then
each step computes, per row r, max(0, max_{e: eu[e]=r} dp[ev[e], :]) == scatter_reduce_(amax, include_self=True)
into zeros (max is order independent -> exact), followed by the per-row update of the reference step.
Float16 arithmetic is rounded after every op exactly as eager PyTorch does (op-math float32, result -> fp16).

Drop-in replacements (same signature/return) for
    spire.model._fused_map_dp_step, spire.macro_obs_v1._macro_map_dp_step, spire.tactical_mech._tactical_map_dp_step
"""
from __future__ import annotations
import torch
import triton
import triton.language as tl

_cache: dict = {}


def _csr(eu_full: torch.Tensor, ev: torch.Tensor, R: int):
    """CSR of edges by destination row; cached on the identity of the (expanded) eu tensor of this extraction."""
    ent = _cache.get("csr")
    if ent is not None and ent[0] is eu_full and ent[1] is ev:
        return ent[2], ent[3]
    eu = eu_full[:, 0]
    key, order = torch.sort(eu, stable=True)
    src = ev.index_select(0, order).to(torch.int32)
    row_ptr = torch.searchsorted(key, torch.arange(R + 1, device=eu.device, dtype=key.dtype)).to(torch.int32)
    _cache["csr"] = (eu_full, ev, row_ptr, src)
    return row_ptr, src


def _aux(key_obj, build):
    ent = _cache.get("aux")
    if ent is not None and ent[0] is key_obj:
        return ent[1]
    a = build()
    _cache["aux"] = (key_obj, a)
    return a


@triton.jit
def _r(x):  # round to fp16 and back (eager fp16 op result)
    return x.to(tl.float16).to(tl.float32)


@triton.jit
def _clamp(x, lo, hi):  # torch.clamp: min(max(x, lo), hi)
    return tl.minimum(tl.maximum(x, lo), hi)


@triton.jit
def _dp_step_kernel(dp_ptr, out_ptr, row_ptr, src_ptr, R, BT,
                    tb_ptr, tm_ptr, tlo_ptr, thi_ptr, aux_ptr,
                    C: tl.constexpr, CP: tl.constexpr, MODE: tl.constexpr, BLOCK_R: tl.constexpr):
    # MODE 0: tactical (12 ch), 1: macro (11 ch), 2: fused (12 tactical + 11 macro)
    pid = tl.program_id(0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, CP)
    rmask = rows < R
    cmask = cols < C
    start = tl.load(row_ptr + rows, mask=rmask, other=0)
    end = tl.load(row_ptr + rows + 1, mask=rmask, other=0)
    deg = end - start
    maxdeg = tl.max(deg, axis=0)
    acc = tl.zeros((BLOCK_R, CP), dtype=tl.float32)
    for k in range(0, maxdeg):
        ok = k < deg
        s = tl.load(src_ptr + start + k, mask=ok, other=0)
        v = tl.load(dp_ptr + s[:, None] * C + cols[None, :], mask=ok[:, None] & cmask[None, :], other=0.0)
        acc = tl.maximum(acc, v.to(tl.float32))
    upd = rows < BT
    m2 = upd[:, None] & cmask[None, :]
    c2 = cols[None, :]
    BIG = 32.0
    res = acc
    if MODE != 1:  # tactical channels 0..11
        tc = tl.minimum(c2, 11)
        toff = rows[:, None] * 12 + tc
        tmask = m2 & (c2 < 12)
        bias = tl.load(tb_ptr + toff, mask=tmask, other=0.0).to(tl.float32)
        mult = tl.load(tm_ptr + toff, mask=tmask, other=0.0).to(tl.float32)
        lo = tl.load(tlo_ptr + toff, mask=tmask, other=0.0).to(tl.float32)
        hi = tl.load(thi_ptr + toff, mask=tmask, other=0.0).to(tl.float32)
        tval = _clamp(_r(bias + _r(acc * mult)), lo, hi)
        res = tl.where(c2 < 12, tval, res)
    if MODE != 0:  # macro channels
        OFF: tl.constexpr = 12 if MODE == 2 else 0
        k = c2 - OFF
        a = aux_ptr + rows * 9
        mnf = tl.load(a + 0, mask=upd, other=0.0).to(tl.float32)[:, None]
        hout = tl.load(a + 1, mask=upd, other=0.0).to(tl.float32)[:, None] > 0.5
        elite = tl.load(a + 2, mask=upd, other=0.0).to(tl.float32)[:, None]
        rest = tl.load(a + 3, mask=upd, other=0.0).to(tl.float32)[:, None]
        restb = tl.load(a + 4, mask=upd, other=0.0).to(tl.float32)[:, None] > 0.5
        notrest = tl.load(a + 5, mask=upd, other=0.0).to(tl.float32)[:, None]
        shopf = tl.load(a + 6, mask=upd, other=0.0).to(tl.float32)[:, None]
        fight = tl.load(a + 7, mask=upd, other=0.0).to(tl.float32)[:, None]
        ismn = tl.load(a + 8, mask=upd, other=0.0).to(tl.float32)[:, None] > 0.5
        shopb = shopf > 0.5
        mx0 = tl.sum(tl.where(c2 == OFF, acc, 0.0), axis=1)[:, None]
        n012 = _clamp(_r(tl.where(k == 0, elite, tl.where(k == 1, rest, shopf)) + _r(acc * mnf)), 0.0, BIG)
        sub = tl.where(k == 3, elite, tl.where(k == 4, rest, fight))
        n345 = _clamp(tl.where(ismn, tl.where(hout, _r(acc - sub), _r(BIG - sub)), 0.0), -BIG, BIG)
        n345 = tl.where((k == 5) & restb, BIG, n345)
        n6 = _clamp(_r(tl.where(restb, 0.0, elite) + _r(acc * notrest)), 0.0, BIG)
        n7 = _clamp(tl.where(restb, _r(1.0 + mx0), tl.where(acc > 0.5, _r(acc + elite), 0.0)), 0.0, BIG)
        n8 = _clamp(tl.where(ismn & hout, _r(acc + 1.0), 0.0), 0.0, BIG)
        n9 = _clamp(_r(acc - 1.0), 0.0, BIG)
        n9 = tl.where(((k == 9) & restb) | ((k == 10) & shopb), BIG, n9)
        mv = tl.where(k <= 2, n012, tl.where(k <= 5, n345, tl.where(k == 6, n6, tl.where(k == 7, n7,
                      tl.where(k == 8, n8, n9)))))
        res = tl.where(k >= 0, mv, res)
    res = tl.where(upd[:, None], res, acc)
    tl.store(out_ptr + rows[:, None] * C + c2, res.to(tl.float16), mask=rmask[:, None] & cmask[None, :])


def _launch(dp, eu_full, ev, BT, mode, tact=None, aux=None):
    assert dp.dtype == torch.float16 and dp.is_contiguous()
    R, C = dp.shape
    row_ptr, src = _csr(eu_full, ev, R)
    out = torch.empty_like(dp)
    dummy = dp
    tb, tm, tlo, thi = tact if tact is not None else (dummy,) * 4
    if tact is not None:
        assert all(t.is_contiguous() and t.dtype == torch.float16 and t.shape == (BT, 12) for t in tact)
    BLOCK_R = 64
    _dp_step_kernel[(triton.cdiv(R, BLOCK_R),)](
        dp, out, row_ptr, src, R, BT, tb, tm, tlo, thi, aux if aux is not None else dummy,
        C=C, CP=triton.next_power_of_2(C), MODE=mode, BLOCK_R=BLOCK_R, num_warps=4)
    return out


def _macro_aux(is_mn, is_mn_f, has_out, elite, rest, rest_b, not_rest, shop_b, fight):
    h = torch.float16
    return torch.stack([is_mn_f.to(h), has_out.to(h), elite.to(h), rest.to(h), rest_b.to(h), not_rest.to(h),
                        shop_b.to(h), fight.to(h), is_mn.to(h)], dim=1).contiguous()


def tactical_map_dp_step(dp, eu12, ev, bias, mult, lo, hi):
    return _launch(dp, eu12, ev, bias.shape[0], 0, tact=(bias, mult, lo, hi))


def macro_map_dp_step(dp, eu11, ev, t_is_mn, t_is_mn_f, has_out_edge, t_elite, t_rest, t_rest_b, t_not_rest,
                      t_shop_b, t_fight):
    aux = _aux(t_is_mn, lambda: _macro_aux(t_is_mn, t_is_mn_f, has_out_edge, t_elite, t_rest, t_rest_b,
                                           t_not_rest, t_shop_b, t_fight))
    return _launch(dp, eu11, ev, t_is_mn.shape[0], 1, aux=aux)


def fused_map_dp_step(dp23, eu23, ev, t_bias, t_mult, t_lo, t_hi, m_is_mn, m_is_mn_f, m_has_out_edge, m_elite,
                      m_rest, m_rest_b, m_not_rest, m_shop_b, m_fight):
    aux = _aux(m_is_mn, lambda: _macro_aux(m_is_mn, m_is_mn_f, m_has_out_edge, m_elite, m_rest, m_rest_b,
                                           m_not_rest, m_shop_b, m_fight))
    return _launch(dp23, eu23, ev, t_bias.shape[0], 2, tact=(t_bias, t_mult, t_lo, t_hi), aux=aux)
