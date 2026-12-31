// rowwire.py's stream transforms (same bytes as the numpy code). n: (S,10) i64
#include <stdint.h>
typedef int64_t i64; typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32;
// keys (row << sb | col, sorted per sample) -> entries per row (cnt, R bytes), in-row column deltas as low / high byte planes (hi = 0: one plane). 0, or 1 unsorted, 2 row > 255 entries
int enc_keys(i64 S, const i64 *n, i64 j, int sb, const u32 *k, u8 *cnt, u8 *lo, u8 *hi) {
  i64 p = 0, r0 = 0; const u32 mask = (1u << sb) - 1;
  for (i64 s = 0; s < S; s++) {
    const i64 *q = n + 10 * s, rows = q[4] + q[5] + q[6] + q[7] + 1 + q[9]; for (i64 r = 0; r < rows; r++) cnt[r0 + r] = 0;
    i64 pr = -1; u32 pc = 0;
    for (i64 e = p + q[j]; p < e; p++) {
      const i64 r = k[p] >> sb; const u32 c = k[p] & mask; u32 d; if (r >= rows || r < pr || (r == pr && c < pc)) return 1;
      d = r == pr ? c - pc : c; pr = r; pc = c; if (cnt[r0 + r] == 255) return 2;
      cnt[r0 + r]++; lo[p] = (u8)d; if (hi) hi[p] = (u8)(d >> 8);
    }
    r0 += rows;
  }
  return 0;
}
i64 dec_keys(i64 S, const i64 *n, int sb, const u8 *cnt, const u8 *lo, const u8 *hi, u32 *k) {
  i64 p = 0;
  for (i64 s = 0; s < S; s++) {
    const i64 *q = n + 10 * s, rows = q[4] + q[5] + q[6] + q[7] + 1 + q[9];
    for (i64 r = 0; r < rows; r++) { u32 c = 0; const u32 h = (u32)r << sb; for (int e = *cnt++; e > 0; e--, p++) { c += hi ? (u32)lo[p] | (u32)hi[p] << 8 : lo[p]; k[p] = h | c; } }
  }
  return p;
}
// (m, w) array of u16 <-> w times (low plane, high plane)
void split16(i64 m, i64 w, const u16 *x, u8 *o) { for (i64 c = 0; c < w; c++) { u8 *a = o + 2 * m * c, *b = a + m; for (i64 i = 0; i < m; i++) { const u16 v = x[i * w + c]; a[i] = (u8)v; b[i] = (u8)(v >> 8); } } }
void join16(i64 m, i64 w, const u8 *o, u16 *x) { for (i64 c = 0; c < w; c++) { const u8 *a = o + 2 * m * c, *b = a + m; for (i64 i = 0; i < m; i++) x[i * w + c] = (u16)(a[i] | b[i] << 8); } }

// ---------------------------------------------------------------- many blocks at once, in threads (one call: the caller's interpreter lock is released once)
#include <pthread.h>
#include <string.h>
#include <stddef.h>
size_t ZSTD_decompress(void *, size_t, const void *, size_t); unsigned ZSTD_isError(size_t); int LZ4_decompress_safe(const char *, char *, int, int);
typedef struct { void (*f)(void *, i64); void *a; i64 n; i64 *next; } Job;
static void *work(void *p) { Job *j = p; for (;;) { const i64 i = __atomic_fetch_add(j->next, 1, __ATOMIC_RELAXED); if (i >= j->n) return 0; j->f(j->a, i); } }
static void par(void (*f)(void *, i64), void *a, i64 n, int nt) {
  i64 next = 0; Job j = {f, a, n, &next}; pthread_t t[64]; int k = 0; if (nt > 64) nt = 64;
  for (; k < nt - 1 && k < n - 1; k++) if (pthread_create(&t[k], 0, work, &j)) break;
  work(&j); while (k) pthread_join(t[--k], 0);
}
typedef struct { const u8 **src; const i64 *len, *off, *nb; const int32_t *how; u8 *out; i64 *bad; } Un;
static void un1(void *p, i64 i) {
  Un *u = p; i64 m; u8 *o = u->out + u->off[i];
  if (u->how[i] == 0) { m = u->len[i]; if (m == u->nb[i]) memcpy(o, u->src[i], m); }
  else if (u->how[i] == 1) m = LZ4_decompress_safe((const char *)u->src[i], (char *)o, (int)u->len[i], (int)u->nb[i]);
  else { const size_t z = ZSTD_decompress(o, u->nb[i], u->src[i], u->len[i]); m = ZSTD_isError(z) ? -1 : (i64)z; }
  if (m != u->nb[i]) __atomic_store_n(u->bad, i + 1, __ATOMIC_RELAXED);
}
// block i: src[i] (len[i] bytes, how[i]) -> out + off[i], nb[i] bytes. 0 or 1 + a corrupt block
i64 unpack_many(i64 n, const u8 **src, const i64 *len, const int32_t *how, u8 *out, const i64 *off, const i64 *nb, int nt) { i64 bad = 0; Un u = {src, len, off, nb, how, out, &bad}; par(un1, &u, n, nt); return bad; }
typedef struct { const u8 *body; const i64 *off, *nb, *s0, *n, *at; u32 *key, *ikey; u16 *val, *ival, *tok, *kid, *var, *act, *edge; u8 *own; i64 *bad; } De;
static void de1(void *p, i64 i) {
  De *d = p; const i64 a = d->s0[i], S = d->s0[i + 1] - a, *n = d->n + 10 * a, *t = d->at + 10 * i; const u8 *x = d->body + d->off[i] + 41 * S, *e = d->body + d->off[i] + d->nb[i]; i64 m[10] = {0}, R = S;
  for (i64 s = 0; s < S; s++) for (int c = 0; c < 10; c++) m[c] += n[10 * s + c];
  R += m[4] + m[5] + m[6] + m[7] + m[9];
  if (x + 2 * R + 4 * m[0] + 3 * m[2] + 4 * m[4] + 8 * m[5] + 8 * m[6] + 6 * m[7] + 6 * m[8] + m[4] + m[5] + m[6] + m[7] != e) goto bad;
  for (int q = 0; q < 2; q++) {
    const i64 k = m[2 * q]; i64 c = 0; for (i64 r = 0; r < R; r++) c += x[r]; if (c != k) goto bad;
    dec_keys(S, n, q ? 4 : 11, x, x + R, q ? 0 : x + R + k, (q ? d->ikey + t[2] : d->key + t[0])); x += R + (q ? k : 2 * k); join16(k, 1, x, q ? d->ival + t[2] : d->val + t[0]); x += 2 * k;
  }
  u16 *o[5] = {d->tok, d->kid, d->var, d->act, d->edge}; const int w[5] = {2, 4, 4, 3, 3};
  for (int q = 0; q < 5; q++) { join16(m[4 + q], w[q], x, o[q] + w[q] * t[4 + q]); x += 2 * w[q] * m[4 + q]; }
  memcpy(d->own + t[4] + t[5] + t[6] + t[7], x, m[4] + m[5] + m[6] + m[7]); return;
bad: __atomic_store_n(d->bad, i + 1, __ATOMIC_RELAXED);
}
// block i holds samples s0[i]..s0[i+1]; n (all samples, 10); at (blocks, 10): entries before block i in every output array
i64 decode_many(i64 N, const u8 *body, const i64 *off, const i64 *nb, const i64 *s0, const i64 *n, const i64 *at, u32 *key, u16 *val, u32 *ikey, u16 *ival, u16 *tok, u16 *kid, u16 *var, u16 *act, u16 *edge, u8 *own, int nt) {
  i64 bad = 0; De d = {body, off, nb, s0, n, at, key, ikey, val, ival, tok, kid, var, act, edge, own, &bad}; par(de1, &d, N, nt); return bad;
}
