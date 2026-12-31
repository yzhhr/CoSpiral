// Batch driver of libmerge.c (the learner's per-seat merge, included unchanged): one call builds the record batch of a whole round.
// gcc -O3 -march=x86-64-v3 -fPIC -shared -pthread -I<dir of libmerge.c> -o libmergemany.so mergemany.c
#include "libmerge.c"
#include <pthread.h>
#define NC 10  // columns of RowBatch.n
#define NP 9   // key val ikey ival tok kid var act edge
static const int SZ[NP] = {4, 2, 4, 2, 4, 8, 8, 6, 6};
typedef struct {
  i64 lo, hi; const i64 *off, *rec, *n, *st, *ost, *cand, *seat, *cl, *ncl, *base, *obase; const char **in; const i8 *own; const i32 *tcol; i64 ckid; char **out; i8 *oown; i64 *on, *unc, uncap, nunc; int rc;
} J;
static void *run(void *p) {
  J *j = p;
  for (i64 k = j->lo; k < j->hi; k++) {
    const i64 a = j->off[k], nc = j->off[k + 1] - a, *b = j->base + NC * k; char *o[NP];
    for (int q = 0; q < NP; q++) o[q] = j->out[q] + b[q] * SZ[q];
    i8 *ow = j->oown + j->obase[k];
    if (nc == 1) {
      const i64 r = j->rec[a], *n = j->n + NC * r, *s = j->st + NC * r;
      for (int q = 0; q < NP; q++) memcpy(o[q], j->in[q] + s[q] * SZ[q], n[q] * SZ[q]);
      memcpy(ow, j->own + j->ost[r], n[4] + n[5] + n[6] + n[7]); memcpy(j->on + NC * k, n, 8 * NC); continue;
    }
    i64 n[8 * NC], nu = 0; const void *P[NP][8]; const i8 *w[8]; i64 unc[512];
    if (nc > 8) { j->rc = 99; return 0; }
    for (i64 i = 0; i < nc; i++) {
      const i64 r = j->rec[a + i]; memcpy(n + NC * i, j->n + NC * r, 8 * NC); w[i] = j->own + j->ost[r];
      for (int q = 0; q < NP; q++) P[q][i] = j->in[q] + j->st[NC * r + q] * SZ[q];
    }
    i64 cf = 0, ci = 0; for (i64 i = 0; i < nc; i++) cf += n[NC * i], ci += n[NC * i + 2];
    int rc = merge(nc, n, (const u32 **)P[0], (const u16 **)P[1], (const u32 **)P[2], (const u16 **)P[3], (const i16 **)P[4], (const i16 **)P[5], (const i16 **)P[6], (const i16 **)P[7], (const i16 **)P[8], w,
      j->cand + a, j->seat + a, j->tcol, j->ckid, j->cl + 4 * k, j->ncl[k], (u32 *)o[0], (u16 *)o[1], cf, (u32 *)o[2], (u16 *)o[3], ci, (i16 *)o[4], (i16 *)o[5], n[5] * nc + 512 * nc, (i16 *)o[6], ow, j->on + NC * k, unc, 256, &nu);
    if (rc) { j->rc = rc; return 0; }
    memcpy(o[7], P[7][0], n[7] * SZ[7]); memcpy(o[8], P[8][0], n[8] * SZ[8]); j->nunc += nu;
  }
  return 0;
}
// nd decisions; decision k = records rec[off[k]..off[k+1]). st: first entry of every record per part, ost: of its owners. out[q]: capacity from sizes().
// Returns 0 or merge()'s error; total[q] = entries of part q, total[9] = owners, total[10] = cells the merge could not place.
int merge_many(i64 nd, const i64 *off, const i64 *rec, const i64 *n, const i64 *st, const i64 *ost, const char **in, const i8 *own, const i64 *cand, const i64 *seat, const i32 *tcol, i64 ckid,
               const i64 *cl, const i64 *ncl, char **out, i8 *oown, i64 *on, i64 *total, i64 nthr) {
  i64 *base = malloc(8 * (NC + 1) * (nd + 1)), *ob = base + NC * (nd + 1), c[NC] = {0}, o = 0;
  for (i64 k = 0; k < nd; k++) {
    memcpy(base + NC * k, c, 8 * NC); ob[k] = o; const i64 a = off[k], nc = off[k + 1] - a, *f = n + NC * rec[a]; i64 kid = nc == 1 ? f[5] : f[5] * nc + 512 * nc;
    for (i64 i = 0; i < nc; i++) { const i64 *r = n + NC * rec[a + i]; for (int q = 0; q < 4; q++) c[q] += r[q]; }
    c[4] += f[4]; c[5] += kid; c[6] += f[6]; c[7] += f[7]; c[8] += f[8]; o += f[4] + kid + f[6] + f[7];
  }
  if (nthr > 8) nthr = 8;
  if (nthr < 1 || nd < 8) nthr = 1;
  J j[8]; pthread_t t[8]; int rc = 0; i64 nu = 0;
  for (i64 i = 0; i < nthr; i++) {
    j[i] = (J){nd * i / nthr, nd * (i + 1) / nthr, off, rec, n, st, ost, cand, seat, cl, ncl, base, ob, in, own, tcol, ckid, out, oown, on, 0, 0, 0, 0};
    if (i) pthread_create(t + i, 0, run, j + i);
  }
  run(j); for (i64 i = 1; i < nthr; i++) pthread_join(t[i], 0);
  for (i64 i = 0; i < nthr; i++) { if (j[i].rc) rc = j[i].rc; nu += j[i].nunc; }
  memset(total, 0, 88); total[10] = nu;
  if (!rc) for (i64 k = 0; k < nd; k++) {  // close the gaps
    const i64 *m = on + NC * k; i64 w = m[4] + m[5] + m[6] + m[7];
    for (int q = 0; q < NP; q++) { if (total[q] != base[NC * k + q]) memmove(out[q] + total[q] * SZ[q], out[q] + base[NC * k + q] * SZ[q], m[q] * SZ[q]); total[q] += m[q]; }
    memmove(oown + total[9], oown + ob[k], w); total[9] += w;
  }
  free(base); return rc;
}
