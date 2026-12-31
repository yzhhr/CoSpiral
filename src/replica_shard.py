"""Opt-in patch of spire.replica.Replica: gradient sum and parameter broadcast without the hub at card A.
The hub (spire.replica) receives K-1 full gradients and sends K-1 full parameter copies through one link. Here the flat vector is cut into shards:
  combine: card j receives shard j from every other card, adds them in the same fixed order (A, 1, 2, ...), and sends the sum to A.
  sync   : A sends each replica one of K-1 shards, the replicas pass them on to each other.
Same additions in the same order, so gradients and parameters are bit-identical to the hub's; clipping, AdamW and EMA stay on A.
Every card has one outgoing and one incoming stream: transfers of different pairs run at the same time. install() before the learner is built."""
import torch
from spire import replica as R


def _cuts(n, k): return [min(n, -(-(n * i // k) // 128) * 128) for i in range(k)] + [n]


class _St:
    def __init__(s, rep):
        s.dev = [rep.a_device, *(w.device for w in rep.workers)]; s.K = len(s.dev); n = s.n = rep.send.numel()
        s.out, s.inn = [torch.cuda.Stream(device=d) for d in s.dev], [torch.cuda.Stream(device=d) for d in s.dev]
        s.g, s.p = _cuts(n, s.K), _cuts(n, s.K - 1)
        s.ga, s.sum = torch.zeros(n, device=rep.a_device), torch.zeros(n, device=rep.a_device)
        off = [v.data_ptr() - rep.send.data_ptr() for v in rep.send_views]; view = lambda t: [t[o // 4:o // 4 + p.numel()].view_as(p) for o, p in zip(off, rep.params_a)]  # noqa: E731
        s.ga_v, s.sum_v = view(s.ga), view(s.sum)
        s.buf = [[None if i == j else torch.zeros(s.g[j + 1] - s.g[j], device=s.dev[j]) for i in range(s.K)] for j in range(s.K)]
        s.res = [s.sum[:s.g[1]], *(torch.zeros(s.g[j + 1] - s.g[j], device=s.dev[j]) for j in range(1, s.K))]

    def move(s, i, j, dst, src):
        """card i -> card j on i's outgoing and j's incoming stream (torch orders the two around the copy)"""
        with torch.cuda.stream(s.out[i]), torch.cuda.stream(s.inn[j]): dst.copy_(src, non_blocking=True)


def _st(rep):
    if not hasattr(rep, "_shard"): rep._shard = _St(rep)
    return rep._shard


@torch.no_grad()
def _combine(self, grads_a, mb_kl_a):
    s = _st(self); K, g = s.K, s.g; cur = [torch.cuda.current_stream(d) for d in s.dev]
    cur[0].wait_stream(s.out[0]); torch._foreach_copy_(s.ga_v, grads_a); flat = [s.ga, *(w.gflat for w in self.workers)]
    for j in range(K): s.out[j].wait_stream(cur[j]); s.inn[j].wait_stream(cur[j])
    for r in range(1, K):
        for i in range(K): j = (i + r) % K; s.move(i, j, s.buf[j][i], flat[i][g[j]:g[j + 1]])
    for j in range(K):
        with torch.cuda.stream(s.inn[j]):
            t = [flat[i][g[j]:g[j + 1]] if i == j else s.buf[j][i] for i in range(K)]; torch.add(t[0], t[1], out=s.res[j])
            for x in t[2:]: s.res[j].add_(x)
    for j in range(1, K): s.out[j].wait_stream(s.inn[j]); s.move(j, 0, s.sum[g[j]:g[j + 1]], s.res[j])
    cur[0].wait_stream(s.inn[0]); torch._foreach_copy_(grads_a, s.sum_v)
    for j in range(1, K): cur[j].wait_stream(s.out[j]); cur[j].wait_stream(s.inn[j])  # sync() zeroes gflat, the next backward writes it
    kl = mb_kl_a
    for w in self.workers: w.kl_recv.copy_(w.stepper.mb_kl, non_blocking=True); kl = kl + w.kl_recv
    return kl


@torch.no_grad()
def _sync(self):
    s = _st(self); K, p = s.K, s.p; cur = [torch.cuda.current_stream(d) for d in s.dev]
    cur[0].wait_stream(s.out[0])  # the last broadcast has left the send buffer
    torch._foreach_copy_(self.send_views, self.params_a); fl = [None, *(w.pflat for w in self.workers)]
    for j in range(K): s.out[j].wait_stream(cur[j]); s.inn[j].wait_stream(cur[j])
    sl = [slice(p[q], p[q + 1]) for q in range(K - 1)]
    for j in range(1, K): s.move(0, j, fl[j][sl[j - 1]], self.send[sl[j - 1]])
    for j in range(1, K): s.out[j].wait_stream(s.inn[j])
    for r in range(1, K - 1):
        for i in range(1, K): j = (i - 1 + r) % (K - 1) + 1; s.move(i, j, fl[j][sl[i - 1]], fl[i][sl[i - 1]])
    for j, w in enumerate(self.workers, 1):
        cur[j].wait_stream(s.inn[j]); cur[j].wait_stream(s.out[j])
        with torch.cuda.device(w.device): w.gflat.zero_()


def install(): R.Replica.combine, R.Replica.sync = _combine, _sync
