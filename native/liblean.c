// Second pass of the learner's collation (after pack_collate, flat lists): index arrays for atomics-free sums (sumops.py) and distinct var rows.
// Every linear map "destination row += source row" is given twice: by destination (perm, off) for the forward, by source (perm, off) for the backward.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef int64_t i64; typedef int32_t i32; typedef uint32_t u32; typedef uint16_t u16; typedef uint64_t u64;
// pairs (d, s), m of them, given twice by the caller's fill order: counting sort by k -> perm lists v; unused tail of perm = 0
static void group(i64 m, const i32 *k, const i32 *v, i64 n, i64 cap, i32 *perm, i32 *off) {
  memset(off, 0, sizeof(i32) * (n + 1));
  for (i64 i = 0; i < m; i++) off[k[i] + 1]++;
  for (i64 i = 0; i < n; i++) off[i + 1] += off[i];
  for (i64 i = 0; i < m; i++) perm[off[k[i]]++] = v[i];
  memmove(off + 1, off, sizeof(i32) * n); off[0] = 0;
  memset(perm + m, 0, sizeof(i32) * (cap - m));
}
static inline u64 mix(u64 x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; return x ^ (x >> 33); }

// content hash of every var row of a RowBatch (once per segment). rows with a link get a hash of their own (their input depends on the sample)
void var_hash(i64 S, const i64 *st, const i64 *n, const u32 *key, const u16 *val, const u32 *ikey, const u16 *ival, const int16_t *var, u64 *h) {
  for (i64 s = 0; s < S; s++) {
    const i64 *a = st + 10 * s, *m = n + 10 * s; const i64 lo = m[4] + m[5], c = m[6]; u64 *q = h + a[6];
    for (i64 i = 0; i < c; i++) { const int16_t *v = var + 4 * (a[6] + i); q[i] = v[0] >= 0 || v[1] >= 0 ? mix(0x9e3779b97f4a7c15ULL * (u64)(a[6] + i + 1)) | 1 : 0; }
    for (i64 i = 0; i < m[0]; i++) { const u32 k = key[a[0] + i]; const i64 r = (i64)(k >> 11) - lo; if (r >= 0 && r < c) q[r] += mix(((u64)(k & 2047) << 16 | val[a[1] + i]) + 1); }
    for (i64 i = 0; i < m[2]; i++) { const u32 k = ikey[a[2] + i]; const i64 r = (i64)(k >> 4) - lo; if (r >= 0 && r < c) q[r] += mix(((u64)(k & 15) << 16 | ival[a[3] + i]) + 0x100000001ULL); }
  }
}
// distinct var rows of samples idx: uid per var row (order of pack_collate), returns their number. A distinct row is used at most MAXUSE times.
#define MAXUSE 256
i64 var_uid(i64 nb, const i64 *idx, const i64 *st, const i64 *n, const u64 *h, i32 *uid) {
  i64 nv = 0; for (i64 b = 0; b < nb; b++) nv += n[10 * idx[b] + 6];
  int lg = 4; while ((1LL << lg) < 2 * nv) lg++;
  const i64 M = (1LL << lg) - 1; u64 *t = calloc(M + 1, 8); i32 *u = malloc(4 * (M + 1)), *c = malloc(4 * (M + 1)); i64 k = 0, r = 0;
  for (i64 b = 0; b < nb; b++) {
    const i64 s = idx[b]; const u64 *q = h + st[10 * s + 6];
    for (i64 i = 0; i < n[10 * s + 6]; i++) {
      const u64 x = q[i] ? q[i] : 1; i64 j = (i64)(x & M); while (t[j] && t[j] != x) j = (j + 1) & M;
      if (!t[j]) { t[j] = x; u[j] = (i32)k++; c[j] = 0; } else if (c[j] == MAXUSE) { u[j] = (i32)k++; c[j] = 0; }
      c[j]++; uid[r++] = u[j];
    }
  }
  free(t); free(u); free(c); return k;
}
// pieces of at most P entries: every key's list off[k]..off[k+1] is cut; keys [lo, hi) go to piece slots [0, cap) of co (cap+1) / cd. returns 0 or 1
static int pieces(const i32 *off, i64 lo, i64 hi, i64 P, i64 cap, i32 *co, i32 *cd) {
  i64 k = 0; const i32 end = off[hi];
  for (i64 t = lo; t < hi; t++) for (i64 e = off[t]; e < off[t + 1]; e += P) { if (k == cap) return 1; co[k] = (i32)e; cd[k++] = (i32)(t - lo); }
  for (i64 i = k; i <= cap; i++) co[i] = end;
  for (i64 i = k; i < cap; i++) cd[i] = 0;
  return 0;
}
// head: rows [first token of sample b < S | 3 references per action] <- tokens; action <- its sample
void head_lists(i64 B, i64 S, i64 NA, i64 na, i64 BT, const i32 *tok0, const i32 *ref, const i32 *asid, i32 *p, i32 *o, i32 *bp, i32 *bo, i32 *ap, i32 *ao, i32 *abp, i32 *abo) {
  const i64 R = B + 3 * NA; i32 *d = malloc(4 * (R + 1)), *s = malloc(4 * (R + 1)); i64 q = 0;
  for (i64 b = 0; b < S; b++) { d[q] = (i32)b; s[q++] = tok0[b]; }
  for (i64 i = 0; i < 3 * na; i++) if (ref[i] < BT) { d[q] = (i32)(B + i); s[q++] = ref[i]; }
  group(q, d, s, R, R, p, o); group(q, s, d, BT, R, bp, bo);
  for (i64 i = 0; i < na; i++) { d[i] = (i32)i; s[i] = asid[i]; }
  group(na, d, s, NA, NA, ap, ao); group(na, s, d, B, NA, abp, abo); free(d); free(s);
}
// dims: BT Nk Nv NA G Nu Ne cf ci nk nv ne nu B nx capK nT capC;  w, wi: widths.  of/oi/vf/vi rewritten in place for Nu var rows (duplicates dropped)
int lean(const i64 *D, const i64 *w, const i64 *wi, const i32 *uid, const i32 *xgsid, i64 nxr,
         i32 *of, u16 *vf, i32 *oi, u16 *vi, const i32 *link, const i32 *vd, const i32 *vt, const i32 *kp, const i32 *kd, const i32 *kg, const i32 *es, const i32 *ed,
         i32 *lp, i32 *lo, i32 *lbp, i32 *lbo, i32 *vp, i32 *vo, i32 *vbp, i32 *vbo, i32 *hp, i32 *ho, i32 *hbp, i32 *hbo, i32 *pp, i32 *po, i32 *pbp, i32 *pbo,
         i32 *ip, i32 *io, i32 *cp, i32 *co, i32 *cd,
         u16 *fv, i32 *fc, i32 *fo, u16 *gv, i32 *gr, i32 *go, i32 *gd, const i32 *ban, i64 nban) {
  const i64 BT = D[0], Nk = D[1], Nv = D[2], NA = D[3], G = D[4], Nu = D[5], Ne = D[6], cf = D[7], ci = D[8], nk = D[9], nv = D[10], ne = D[11], nu = D[12], B = D[13], capK = D[15], nT = D[16], capC = D[17];
  if (nu > Nu) return 9;
  const i64 r0[5] = {BT, Nk, Nv, NA, G}, r1[5] = {BT, Nk, Nu, NA, G}; i64 a0[6] = {0}, a1[6] = {0}, b0[6] = {0}, b1[6] = {0}, R[6] = {0};
  for (int j = 0; j < 5; j++) { a0[j + 1] = a0[j] + r0[j] * w[j]; a1[j + 1] = a1[j] + r1[j] * w[j]; b0[j + 1] = b0[j] + r0[j] * wi[j]; b1[j + 1] = b1[j] + r1[j] * wi[j]; R[j + 1] = R[j] + r1[j]; }
  char *seen = calloc(nu + 1, 1), *keep = malloc(nv + 1); for (i64 i = 0; i < nv; i++) { keep[i] = !seen[uid[i]]; seen[uid[i]] = 1; }
  // scalars -> by row (fv, fc, fo: rows [tok|kid|var|act|glb]) and by column (gv, gr = row inside its segment; pieces go / gd per segment). copies of var rows are dropped
  const i64 RT = R[5]; i64 C[6] = {0}; for (int j = 0; j < 5; j++) C[j + 1] = C[j] + w[j];
  i32 *rw = malloc(4 * (cf + 1)), *cg = malloc(4 * (cf + 1)), *cn = calloc(C[5] + 1, 4); i64 m = 0, ce = -1, rbeg = 0; int g = 0; i64 row = 0;
  memset(fo, 0, sizeof(i32) * (RT + 1));
  for (i64 i = 0; i < cf && of[i] < a0[5]; i++) {
    const i64 a = of[i];
    if (a >= ce || a < rbeg) { for (g = 0; a >= a0[g + 1]; g++); const i64 z = (a - a0[g]) / w[g]; rbeg = a0[g] + z * w[g]; ce = rbeg + w[g]; row = g == 2 ? (keep[z] ? R[2] + uid[z] : -1) : R[g] + z; }
    if (row < 0) continue;
    const i32 c = (i32)(C[g] + a - rbeg); rw[m] = (i32)row; cg[m] = c; vf[m++] = vf[i]; fo[row + 1]++; cn[c + 1]++;
  }
  for (i64 i = 0; i < RT; i++) fo[i + 1] += fo[i];
  for (i64 i = 0; i < C[5]; i++) cn[i + 1] += cn[i];
  { i32 *pr = malloc(4 * (RT + 1)), *pc = malloc(4 * (C[5] + 1)); memcpy(pr, fo, 4 * (RT + 1)); memcpy(pc, cn, 4 * (C[5] + 1));
    int h = 0; i64 rl = 0;
    for (i64 i = 0; i < m; i++) {
      const i64 rr = rw[i], c = cg[i]; if (rr < R[h] || rr >= R[h + 1]) { for (h = 0; rr >= R[h + 1]; h++); rl = R[h]; }
      const i32 x = pr[rr]++, y = pc[c]++; fv[x] = vf[i]; fc[x] = (i32)(c - C[h]); gv[y] = vf[i]; gr[y] = (i32)(rr - rl);
    }
    memset(fv + m, 0, 2 * (cf - m)); memset(fc + m, 0, 4 * (cf - m)); memset(gv + m, 0, 2 * (cf - m)); memset(gr + m, 0, 4 * (cf - m)); free(pr); free(pc); }
  i64 at = 0; int rc = 0;
  for (int j = 0; j < 5; j++) { const i64 cap = w[j] + cf / 256 + 1; rc |= pieces(cn, C[j], C[j + 1], 256, cap, go + at + j, gd + at); at += cap; }
  free(rw); free(cg); free(cn); if (rc) return 12;
  // ids: (row of [tok|kid|var|act|glb], table row)
  i32 *x = malloc(4 * (ci + 1)), *y = malloc(4 * (ci + 1)); i64 q = 0, end = -1, beg = 0;
  for (i64 i = 0; i < ci && oi[i] < b0[5]; i++) {
    const i64 a = oi[i];
    if (a >= end || a < beg) { for (g = 0; a >= b0[g + 1]; g++); const i64 z = (a - b0[g]) / wi[g]; beg = b0[g] + z * wi[g]; end = beg + wi[g]; row = g == 2 ? (keep[z] ? R[2] + uid[z] : -1) : R[g] + z; }
    if (row >= 0 && vi[i]) { x[q] = (i32)row; y[q++] = vi[i]; }
  }
  for (i64 i = 0; i < nban; i++) { if (q >= ci) { free(seen); free(keep); free(x); free(y); return 13; } x[q] = (i32)(R[5] + ban[2 * i]); y[q++] = ban[2 * i + 1]; }  // banned cards of a sample: B more rows
  group(q, x, y, R[5] + B, ci, ip, io);
  // by table row, cut into pieces of at most 128 entries
  i32 *to = malloc(4 * (nT + 1)); group(q, y, x, nT, ci, cp, to); if (pieces(to, 0, nT, 128, capC, co, cd)) rc = 10;
  // links and edges: rows [tok link | kid link | var source | var target | edge in | edge out] <- token state
  const i64 capL = BT + Nk + 2 * Nu + Ne; i64 cap = capL > capK ? capL : capK; if (cap < 2 * Nv) cap = 2 * Nv; i32 *d = malloc(4 * cap), *s = malloc(4 * cap); q = 0;
  #define PUT(a_, b_) (d[q] = (i32)(a_), s[q++] = (i32)(b_))
  for (i64 i = 0; i < BT; i++) if (link[i] >= 0) PUT(i, link[i]);
  for (i64 i = 0; i < nk; i++) if (link[BT + i] >= 0) PUT(BT + i, link[BT + i]);
  for (i64 i = 0; i < nv; i++) if (keep[i]) { const i32 u = link[BT + Nk + i], v = link[BT + Nk + Nv + i]; if (u >= 0) PUT(BT + Nk + uid[i], u); if (v >= 0) PUT(BT + Nk + Nu + uid[i], v); }
  for (i64 i = 0; i < ne; i++) if (ed[i] < 2 * BT) PUT(BT + Nk + 2 * Nu + ed[i], es[i]);
  group(q, d, s, 3 * BT + Nk + 2 * Nu, capL, lp, lo); group(q, s, d, BT, capL, lbp, lbo);
  // var states -> [tok | kid | act]
  const i64 RV = BT + Nk + NA; q = 0;
  for (i64 i = 0; i < nv; i++) { if (vd[i] < RV) PUT(vd[i], uid[i]); if (vt[i] < RV) PUT(vt[i], uid[i]); }
  group(q, d, s, RV, 2 * Nv, vp, vo); group(q, s, d, Nu, 2 * Nv, vbp, vbo);
  // kid states -> [tok | per-decision rows]; an acting seat's row also gets the rows of its sample
  i32 *fx = calloc(B + 1, 4); for (i64 j = 0; j < nxr; j++) fx[xgsid[j] + 1]++; for (i64 b = 0; b < B; b++) fx[b + 1] += fx[b]; q = 0;  // xgsid ascending
  for (i64 i = 0; i < nk; i++) {
    if (q + 2 + nxr > cap || q + 2 > capK) { rc = 11; break; }
    if (kd[i] < BT) PUT(kd[i], i);
    if (kg[i] < G) { PUT(BT + kg[i], i); if (kg[i] < B) for (i64 j = fx[kg[i]]; j < fx[kg[i] + 1]; j++) { if (q >= capK) { rc = 11; break; } PUT(BT + B + j, i); } }
  }
  if (!rc) { group(q, d, s, BT + G, capK, hp, ho); group(q, s, d, Nk, capK, hbp, hbo); }
  q = 0; for (i64 i = 0; i < nk; i++) if (kp[i] < Nk) PUT(kp[i], i);
  group(q, d, s, Nk, Nk, pp, po); group(q, s, d, Nk, Nk, pbp, pbo);
  free(seen); free(keep); free(x); free(y); free(to); free(d); free(s); free(fx); return rc;
}
