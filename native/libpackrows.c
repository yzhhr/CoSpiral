// Learner collation of fully packed rows (packrows.PackCodec.collate), one pass, called through ctypes (GIL released).
#include <stdint.h>
#include <string.h>
typedef int64_t i64; typedef int32_t i32; typedef int16_t i16; typedef uint32_t u32; typedef uint16_t u16;
#define SINK 256
// st, n: (S,10), n[9] = extra per-decision rows (one per acting seat; tok flag / kid flag v >= 2 names row v - 2); before: (S,9) entry offsets / counts per part (key,val,ikey,ival,tok,kid,var,act,edge); dims: B,T,A,Nk,Nv,Ne,cap_f,cap_i; w, wi: 5 widths each
// returns 0, or a code naming the capacity that is too small
// t0/a0: first flat token / action row of every sample (b*T, b*A for the padded grid); dims B,T,A give BT and NA through dims[8], dims[9]
int pack_collate(i64 nb, const i64 *tb, const i64 *ab, const i64 *idx, const i64 *st, const i64 *n, const i64 *dims, const i64 *w, const i64 *wi,
                 const u32 *key, const u16 *val, const u32 *ikey, const u16 *ival, const i16 *tok, const i16 *kid, const i16 *var, const i16 *act, const i16 *edge,
                 i32 *of, u16 *vf, i32 *oi, u16 *vi, i32 *link, i32 *vd, i32 *vt, i32 *kp, i32 *kd, i32 *kg, i32 *es, i32 *ed, i32 *ar, uint8_t *seat, i32 *srow) {
  const i64 B = dims[0], T = dims[1], A = dims[2], Nk = dims[3], Nv = dims[4], Ne = dims[5], cf = dims[6], ci = dims[7], BT = dims[8], NA = dims[9], N = BT + Nk + Nv + NA, nx = dims[10];
  const i64 rows[5] = {BT, Nk, Nv, NA, B + nx}; i64 x0 = 0; i64 lf[6] = {0}, li[6] = {0};
  for (int j = 0; j < 5; j++) { lf[j + 1] = lf[j] + rows[j] * w[j]; li[j + 1] = li[j] + rows[j] * wi[j]; }
  i64 pf = 0, pi = 0, k0 = 0, v0 = 0, e0 = 0;
  if (nb > B) return 1;
  memset(link, 0xff, sizeof(i32) * (BT + Nk + 2 * Nv)); memset(seat, 0, BT); if (srow) for (i64 i = 0; i < BT; i++) srow[i] = (i32)(i % B);
  for (i64 i = 0; i < 3 * NA; i++) ar[i] = (i32)N;
  for (i64 b = 0; b < nb; b++) {
    const i64 s = idx[b], *a = st + 10 * s, *m = n + 10 * s, xj = B + x0 - 1 - b, c0 = m[4], c1 = m[5], c2 = m[6], c3 = m[7], ne = m[8];
    if (c0 > T || c3 > A || tb[b] + c0 > BT || ab[b] + c3 > NA) return 2;
    if (k0 + c1 > Nk) return 3;
    if (v0 + c2 > Nv) return 4;
    if (e0 + ne > Ne) return 5;
    if (pf + m[0] > cf) return 6;
    if (x0 + m[9] > nx) return 8;
    if (pi + m[2] > ci) return 7;
    const i64 cs[6] = {0, c0, c0 + c1, c0 + c1 + c2, c0 + c1 + c2 + c3, c0 + c1 + c2 + c3 + 1}, first[5] = {tb[b], k0, v0, ab[b], b};
    i64 af[5], ai[5];
    for (int j = 0; j < 5; j++) { af[j] = lf[j] + (first[j] - cs[j]) * w[j]; ai[j] = li[j] + (first[j] - cs[j]) * wi[j]; }
    #define SEGOF(r) ((r) < cs[1] ? 0 : (r) < cs[2] ? 1 : (r) < cs[3] ? 2 : (r) < cs[4] ? 3 : 4)
    for (i64 i = 0; i < m[0]; i++) { const u32 k = key[a[0] + i]; i64 r = k >> 11; const int g = SEGOF(r); if (r > cs[4]) r += xj; of[pf + i] = (i32)(af[g] + r * w[g] + (k & 2047)); }
    memcpy(vf + pf, val + a[1], 2 * m[0]); pf += m[0];
    for (i64 i = 0; i < m[2]; i++) { const u32 k = ikey[a[2] + i]; i64 r = k >> 4; const int g = SEGOF(r); if (r > cs[4]) r += xj; oi[pi + i] = (i32)(ai[g] + r * wi[g] + (k & 15)); }
    memcpy(vi + pi, ival + a[3], 2 * m[2]); pi += m[2];
    const i32 t0 = (i32)tb[b];
    const i16 *q = tok + 2 * a[4];
    for (i64 i = 0; i < c0; i++) { link[t0 + i] = q[2 * i] < 0 ? -1 : q[2 * i] + t0; seat[t0 + i] = q[2 * i + 1] > 0; if (srow) srow[t0 + i] = q[2 * i + 1] > 1 ? (i32)(B + x0 + q[2 * i + 1] - 2) : (i32)b; }
    q = kid + 4 * a[5];
    for (i64 i = 0; i < c1; i++, q += 4) {
      const i64 r = k0 + i; const i32 z = (i32)(r & (SINK - 1));
      link[BT + r] = q[0] < 0 ? -1 : q[0] + t0; kp[r] = q[1] < 0 ? (i32)Nk + z : (i32)(q[1] + k0); kd[r] = q[2] < 0 ? (i32)BT + z : q[2] + t0; kg[r] = q[3] > 1 ? (i32)(B + x0 + q[3] - 2) : q[3] > 0 ? (i32)b : (i32)(B + nx) + z;
    }
    q = var + 4 * a[6];
    for (i64 i = 0; i < c2; i++, q += 4) {
      const i64 r = v0 + i, d = q[2]; const i32 z = (i32)(N - Nv + (r & (SINK - 1)));
      link[BT + Nk + r] = q[0] < 0 ? -1 : q[0] + t0; link[BT + Nk + Nv + r] = q[1] < 0 ? -1 : q[1] + t0;
      vd[r] = d < 0 ? z : d < cs[1] ? (i32)(d + t0) : d < cs[2] ? (i32)(d - cs[1] + k0 + BT) : (i32)(d - cs[3] + ab[b] + BT + Nk); vt[r] = q[3] < 0 ? z : q[3] + t0;
    }
    q = act + 3 * a[7];
    for (i64 i = 0; i < 3 * c3; i++) ar[3 * ab[b] + i] = q[i] < 0 ? (i32)N : q[i] + t0;
    q = edge + 3 * a[8];
    for (i64 i = 0; i < ne; i++, q += 3) {
      const i64 r = e0 + i;
      if (q[0] < 0) { ed[r] = (i32)(2 * BT + (r & (SINK - 1))); es[r] = (i32)(r % BT); } else { ed[r] = (i32)(q[0] + t0 + BT * q[2]); es[r] = q[1] + t0; }
    }
    k0 += c1; v0 += c2; e0 += ne; x0 += m[9];
  }
  for (i64 r = k0; r < Nk; r++) { const i32 z = (i32)(r & (SINK - 1)); kp[r] = (i32)Nk + z; kd[r] = (i32)BT + z; kg[r] = (i32)(B + nx) + z; }
  for (i64 r = v0; r < Nv; r++) vd[r] = vt[r] = (i32)(N - Nv + (r & (SINK - 1)));
  for (i64 r = e0; r < Ne; r++) { ed[r] = (i32)(2 * BT + (r & (SINK - 1))); es[r] = (i32)(r % BT); }
  for (i64 i = pf; i < cf; i++) of[i] = (i32)lf[5];
  memset(vf + pf, 0, 2 * (cf - pf));
  for (i64 i = pi; i < ci; i++) oi[i] = (i32)li[5];
  memset(vi + pi, 0, 2 * (ci - pi));
  return 0;
}

// Actor side: encode()'s host arrays -> per-sample records (packrows.PackCodec.split), one pass per phase. Entries arrive sorted by address, so
// each segment's entries are grouped by sample: count per (sample, segment), then place.
static void part(i64 S, const i64 *c, const i64 *rows, const i64 *per, const i64 *w, int sb, i64 m, const i32 *ad, const u16 *va, u32 *ok, u16 *ov, i64 *cnt, i64 *pos) {
  i64 lim[6] = {0}; for (int j = 0; j < 5; j++) lim[j + 1] = lim[j] + rows[j] * w[j];
  memset(pos, 0, sizeof(i64) * S * 5); memset(cnt, 0, sizeof(i64) * S);
  for (int pass = 0; pass < 2; pass++) {
    int g = 0; i64 s = 0, first = 0, r = 0, rlo = 0, rhi = 0;  // current row r covers addresses [rlo, rhi)
    for (i64 i = 0; i < m; i++) {
      const i64 a = ad[i];
      if (a >= rhi) {
        while (a >= lim[g + 1]) { g++; s = 0; first = 0; }
        r = (a - lim[g]) / w[g]; rlo = lim[g] + r * w[g]; rhi = rlo + w[g];
        if (per[g]) { s = r / per[g]; first = s * per[g]; } else while (s < S && r >= first + c[4 * s + g]) { first += c[4 * s + g]; s++; }
      }
      if (s >= S) continue;
      if (!pass) pos[5 * s + g]++;
      else {
        i64 cs = 0; for (int j = 0; j < g; j++) cs += c[4 * s + j];
        const i64 p = pos[5 * s + g]++; ok[p] = (u32)((cs + r - first) << sb | (a - rlo)); ov[p] = va[i];
      }
    }
    if (!pass) { i64 t = 0; for (i64 q = 0; q < S; q++) for (int j = 0; j < 5; j++) { const i64 k = pos[5 * q + j]; cnt[q] += k; pos[5 * q + j] = t; t += k; } }
  }
}
// c: (S,4) row counts, ne: (S,) edges, dims: B,T,A,Nk,Nv,Ne; x: the index arrays of encode() back to back; pos (S,5) and cnt (S,) are scratch
int pack_split(i64 S, const i64 *c, const i64 *ne, const i64 *dims, const i64 *w, const i64 *wi, i64 nf, const i32 *af, const u16 *vf, i64 ni, const i32 *ai, const u16 *vi, const i32 *x,
               u32 *key, u16 *val, u32 *ikey, u16 *ival, i16 *tok, i16 *kid, i16 *var, i16 *act, i16 *edge, int8_t *own, i64 *n, i64 *pos, i64 *cnt) {
  const i64 B = dims[0], T = dims[1], A = dims[2], Nk = dims[3], Nv = dims[4], Ne = dims[5], BT = B * T, NA = B * A;
  const i64 rows[5] = {BT, Nk, Nv, NA, B}, per[5] = {T, 0, 0, A, 1};
  part(S, c, rows, per, w, 11, nf, af, vf, key, val, cnt, pos); for (i64 s = 0; s < S; s++) n[10 * s] = n[10 * s + 1] = cnt[s];
  part(S, c, rows, per, wi, 4, ni, ai, vi, ikey, ival, cnt, pos); for (i64 s = 0; s < S; s++) n[10 * s + 2] = n[10 * s + 3] = cnt[s];
  const i32 *link = x, *vd = link + BT + Nk + 2 * Nv, *vt = vd + Nv, *kp = vt + Nv, *kd = kp + Nk, *kg = kd + Nk, *es = kg + Nk, *ed = es + Ne, *ar = ed + Ne, *seat = ar + 3 * NA, *ow = seat + BT;
  i64 k0 = 0, v0 = 0, e0 = 0;
  #define REL(q) ((q) >= 0 && (q) < BT ? (i16)((q) - t0) : -1)
  for (i64 s = 0; s < S; s++) {
    const i64 c0 = c[4 * s], c1 = c[4 * s + 1], c2 = c[4 * s + 2], c3 = c[4 * s + 3], t0 = s * T, a0 = s * A;
    for (i64 i = t0; i < t0 + c0; i++) { *tok++ = REL(link[i]); *tok++ = seat[i] != 0; *own++ = (int8_t)ow[i]; }
    for (i64 i = k0; i < k0 + c1; i++) { *kid++ = REL(link[BT + i]); *kid++ = kp[i] < Nk ? (i16)(kp[i] - k0) : -1; *kid++ = REL(kd[i]); *kid++ = kg[i] < B; *own++ = (int8_t)ow[BT + i]; }
    for (i64 i = v0; i < v0 + c2; i++) {
      const i64 d = vd[i]; *var++ = REL(link[BT + Nk + i]); *var++ = REL(link[BT + Nk + Nv + i]);
      *var++ = d < BT ? (i16)(d - t0) : d < BT + Nk ? (i16)(d - BT - k0 + c0) : d < BT + Nk + NA ? (i16)(d - BT - Nk - a0 + c0 + c1 + c2) : -1; *var++ = REL(vt[i]); *own++ = (int8_t)ow[BT + Nk + i];
    }
    for (i64 i = a0; i < a0 + c3; i++) { for (int j = 0; j < 3; j++) *act++ = REL(ar[3 * i + j]); *own++ = (int8_t)ow[BT + Nk + Nv + i]; }
    for (i64 i = e0; i < e0 + ne[s]; i++) { const i64 q = ed[i]; const int g = q < 2 * BT; *edge++ = g ? (i16)(q % BT - t0) : -1; *edge++ = g ? (i16)(es[i] - t0) : -1; *edge++ = g ? (i16)(q / BT) : 0; }
    i64 *m = n + 10 * s; m[9] = 0; m[4] = c0; m[5] = c1; m[6] = c2; m[7] = c3; m[8] = ne[s]; k0 += c1; v0 += c2; e0 += ne[s];
  }
  return 0;
}
