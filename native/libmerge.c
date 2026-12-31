// perseat.merge() in C: one decision with nc candidate seats -> one record. Same output as the Python code.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef int64_t i64; typedef int32_t i32; typedef uint32_t u32; typedef uint16_t u16; typedef int16_t i16; typedef int8_t i8; typedef uint8_t u8;
typedef struct { const u32 *k; const u16 *v; i32 *p; } S;  // sorted cells of one record; cells of row r: p[r]..p[r+1]
static void rowptr(S *s, i64 n, int sb, i64 R) { i64 i = 0; for (i64 r = 0; r <= R; r++) { while (i < n && (i64)(s->k[i] >> sb) < r) i++; s->p[r] = (i32)i; } }
typedef struct { u32 *k; u16 *v; i64 n, cap; int sb; } O;
static int put(O *o, i64 row, u32 col, u16 v) { if (o->n >= o->cap) return 1; o->k[o->n] = (u32)row << o->sb | col; o->v[o->n++] = v; return 0; }
static int is_clear(const i64 *cl, i64 n, i64 key) { for (i64 i = 0; i < n; i++) if (cl[i] == key) return 1; return 0; }
// nc records: n[j] (10 i64), key/val, ikey/ival (as i16 bits), tok (c0,2), kid (c1,4), own; var/act/edge links are compared by the caller's records (pvar.. of every j).
// cand[j], st[j] = token row of the seat; tcol[2048] = SEAT_REF column of a packed token column or -1; cl = (row << 4 | slot) to drop
// out: cells, tok (c0,2), kid (cap_kid,4), var (c2,4), own; on[10]; unc[2*cap_unc] = uncovered (segment, column), nunc. returns 0 or an error code
int merge(i64 nc, const i64 *n, const u32 **key, const u16 **val, const u32 **ikey, const u16 **ival, const i16 **tok, const i16 **kid, const i16 **var, const i16 **act, const i16 **edge, const i8 **own,
          const i64 *cand, const i64 *st, const i32 *tcol, i64 c_kid, const i64 *cl, i64 ncl, u32 *ok, u16 *ov, i64 capf, u32 *oik, u16 *oiv, i64 capi, i16 *otok, i16 *okid, i64 capk, i16 *ovar, i8 *oown, i64 *on, i64 *unc, i64 capu, i64 *nunc) {
  const i64 c0 = n[4], c1 = n[5], c2 = n[6], c3 = n[7], ne = n[8], cut = c0 + c1, glb = cut + c2 + c3, R = glb + 1; int rc = 0; *nunc = 0;
  for (i64 j = 1; j < nc; j++) {
    if (memcmp(n + 10 * j + 4, n + 4, 48)) return 1;
    if (memcmp(var[j], var[0], 8 * c2) || memcmp(act[j], act[0], 6 * c3) || memcmp(edge[j], edge[0], 6 * ne)) return 2;
    for (i64 r = 0; r < c0; r++) if (tok[j][2 * r] != tok[0][2 * r]) return 2;
  }
  u8 *fl = calloc(R, 1), *src = malloc(R); enum { FOLLOW = 1, DUP = 2, REF = 4 };  // src[r]: the record a row comes from; 255 = shared by all
  S f[2][8]; i32 *mem = malloc(4 * 2 * nc * (R + 1)); O o[2] = {{ok, ov, 0, capf, 11}, {oik, oiv, 0, capi, 4}};
  for (i64 j = 0; j < nc; j++) { f[0][j] = (S){key[j], val[j], mem + 2 * j * (R + 1)}; rowptr(&f[0][j], n[10 * j], 11, R); f[1][j] = (S){ikey[j], ival[j], mem + (2 * j + 1) * (R + 1)}; rowptr(&f[1][j], n[10 * j + 2], 4, R); }
#define FAIL(x) do { rc = x; goto end; } while (0)
  for (i64 r = 0; r < glb; r++) {
    int d = 0; for (i64 j = 1; j < nc; j++) d |= own[j][r] != own[0][r];
    if (d) { if (r < c0 || r >= cut) FAIL(3); for (i64 j = 0; j < nc; j++) if (own[j][r] != cand[j]) FAIL(3); fl[r] = FOLLOW | DUP; }
    src[r] = 255; if (!d) for (i64 j = 0; j < nc; j++) if (own[0][r] == cand[j]) src[r] = (u8)j;
  }
  src[glb] = 255;
  // seat-dependent cells of shared rows: walk the sorted cells of all records together
  for (int q = 0; q < 2; q++) for (i64 r = 0; r < glb; r++) {
    if (src[r] != 255 || (fl[r] & FOLLOW)) continue;
    i32 p[8]; for (i64 j = 0; j < nc; j++) p[j] = f[q][j].p[r];
    for (;;) {
      u32 k = 0xffffffffu; for (i64 j = 0; j < nc; j++) if (p[j] < f[q][j].p[r + 1] && f[q][j].k[p[j]] < k) k = f[q][j].k[p[j]];
      if (k == 0xffffffffu) break;
      int same = 1; u16 v = 0; for (i64 j = 0; j < nc; j++) { if (p[j] < f[q][j].p[r + 1] && f[q][j].k[p[j]] == k) { const u16 w = f[q][j].v[p[j]++]; if (j && w != v) same = 0; v = w; } else { same = 0; if (!j) v = 0; } }
      if (same) continue;
      if (r >= c0 && r < cut) { fl[r] |= DUP; continue; }
      const u32 col = k & ((1u << o[q].sb) - 1);
      if (q == 0 ? r < c0 && tcol[col] >= 0 : is_clear(cl, ncl, k)) { if (q == 0) fl[r] |= REF; continue; }
      if (*nunc < capu) { unc[2 * *nunc] = q << 1 | (r >= c0); unc[2 * *nunc + 1] = col; } ++*nunc;
    }
  }
  i64 X = 0, nd = 0, nr = 0; for (i64 r = c0; r < cut; r++) if (fl[r] & DUP) { nd++; if (!(fl[r] & FOLLOW) && kid[0][4 * (r - c0)] >= 0) FAIL(4); }
#define DEP(kk, vv, r) ({ int e_ = 1; for (i64 i_ = 0; i_ < nc && e_; i_++) { const S *s_ = &f[0][i_]; i32 a_ = s_->p[r]; while (a_ < s_->p[r + 1] && s_->k[a_] < (kk)) a_++; e_ = a_ < s_->p[r + 1] && s_->k[a_] == (kk) && s_->v[a_] == (vv); } !e_; })
  // token rows: owned rows from their seat, shared rows from record 0 without the cells that differ
  for (int q = 0; q < 2; q++) for (i64 r = 0; r < cut; r++) {
    const int j = src[r] == 255 ? 0 : src[r]; const S *s = &f[q][j];
    for (i32 i = s->p[r]; i < s->p[r + 1]; i++) {
      const u32 k = s->k[i], col = k & ((1u << o[q].sb) - 1);
      if (q == 0 && (fl[r] & REF) && tcol[col] >= 0 && DEP(k, s->v[i], r)) continue;
      if (q == 1 && ncl && is_clear(cl, ncl, k)) continue;
      if (put(&o[q], r, col, s->v[i])) FAIL(10 + q);
    }
  }
  for (i64 r = 0; r < c0; r++) { otok[2 * r] = tok[0][2 * r]; otok[2 * r + 1] = 0; for (i64 j = 0; j < nc; j++) if (tok[j][2 * r + 1] > 0) { if (own[0][r] != cand[j]) FAIL(5); otok[2 * r + 1] = (i16)(2 + j); } }
  for (i64 r = c0; r < cut; r++) {
    const int j = src[r] == 255 ? 0 : src[r]; i16 *t = okid + 4 * (r - c0); memcpy(t, kid[j] + 4 * (r - c0), 8);
    if (fl[r] & DUP) { memcpy(t, kid[0] + 4 * (r - c0), 8); if (!(fl[r] & FOLLOW)) t[0] = (i16)st[0]; t[3] = t[3] > 0 ? 2 : 0; }
  }
  memcpy(oown, own[0], cut);
  // new kid rows: per seat its copies of the seat-dependent rows, then its cells on shared tokens
  for (i64 j = 0; j < nc; j++) {
    if (j) for (i64 r = c0; r < cut; r++) if (fl[r] & DUP) {
      if (c1 + X >= capk) FAIL(12);
      i16 *t = okid + 4 * (c1 + X); memcpy(t, kid[j] + 4 * (r - c0), 8); if (!(fl[r] & FOLLOW)) t[0] = (i16)st[j]; t[3] = t[3] > 0 ? (i16)(2 + j) : 0; oown[cut + X] = (i8)cand[j];
      for (int q = 0; q < 2; q++) { const S *s = &f[q][j]; for (i32 i = s->p[r]; i < s->p[r + 1]; i++) { if (q && is_clear(cl, ncl, s->k[i])) continue; if (put(&o[q], cut + X, s->k[i] & ((1u << o[q].sb) - 1), s->v[i])) FAIL(10 + q); } }
      X++;
    }
    for (i64 r = 0; r < c0; r++) if (fl[r] & REF) {
      const i64 b = o[0].n; const S *s = &f[0][j];
      for (i32 i = s->p[r]; i < s->p[r + 1]; i++) { const u32 k = s->k[i]; const i32 t = tcol[k & 2047]; if (t >= 0 && DEP(k, s->v[i], r)) if (put(&o[0], cut + X, (u32)(c_kid + t), s->v[i])) FAIL(10); }
      if (o[0].n == b) continue;
      for (i64 a = b + 1; a < o[0].n; a++) { const u32 k = ok[a]; const u16 v = ov[a]; i64 z = a; for (; z > b && ok[z - 1] > k; z--) { ok[z] = ok[z - 1]; ov[z] = ov[z - 1]; } ok[z] = k; ov[z] = v; }
      if (c1 + X >= capk) FAIL(12);
      i16 *t = okid + 4 * (c1 + X); t[0] = (i16)st[j]; t[1] = -1; t[2] = (i16)r; t[3] = 0; oown[cut + X] = (i8)cand[j]; X++; nr++;
    }
  }
  (void)nr; (void)nd;
  for (int q = 0; q < 2; q++) {
    for (i64 r = cut; r < glb; r++) { const S *s = &f[q][src[r] == 255 ? 0 : src[r]]; for (i32 i = s->p[r]; i < s->p[r + 1]; i++) { if (q && is_clear(cl, ncl, s->k[i])) continue; if (put(&o[q], r + X, s->k[i] & ((1u << o[q].sb) - 1), s->v[i])) FAIL(10 + q); } }
    for (i64 j = 0; j < nc; j++) { const S *s = &f[q][j]; for (i32 i = s->p[glb]; i < s->p[R]; i++) if (put(&o[q], glb + X + 1 + j, s->k[i] & ((1u << o[q].sb) - 1), s->v[i])) FAIL(10 + q); }
  }
  memcpy(ovar, var[0], 8 * c2); for (i64 i = 0; i < c2; i++) if (ovar[4 * i + 2] >= cut) ovar[4 * i + 2] = (i16)(ovar[4 * i + 2] + X);
  memcpy(oown + cut + X, own[0] + cut, glb - cut);
  memcpy(on, n, 80); on[0] = on[1] = o[0].n; on[2] = on[3] = o[1].n; on[5] = c1 + X; on[9] = nc;
end:
  free(fl); free(src); free(mem); return rc;
}
