"""Do direct GPU-to-GPU copies arrive intact? They can be corrupted silently while host copies are fine.
Library: p2p_check.bad_pairs() -> [] or [(src, dst, wrong share, how), ...]   (needs only torch; a few seconds)
Command: python p2p_check.py   exit code 0 = good, 3 = corrupt copies. Run it before any tensor is shared between cards.
The pattern is made on the host, sent to the source card, checked there, copied card to card and compared on the host. Every ordered pair is
tested alone, then all pairs at the same time (as a learner step does)."""
import sys, torch


def bad_pairs(devices=None, mb=64, rounds=2):
    dev = [torch.device(d) for d in (devices if devices is not None else [f"cuda:{i}" for i in range(torch.cuda.device_count())])]; n = mb * 2 ** 18; bad = []
    g = torch.Generator().manual_seed(12345); host = [torch.randint(-2 ** 31, 2 ** 31 - 1, (n,), dtype=torch.int32, generator=g) for _ in dev]; src = [h.to(d) for h, d in zip(host, dev)]
    for h, s, d in zip(host, src, dev):
        if not torch.equal(s.cpu(), h): bad.append((str(d), "host", float((s.cpu() != h).float().mean()), "host round trip"))
    pairs = [(i, j) for i in range(len(dev)) for j in range(len(dev)) if i != j]

    def look(out, how):
        for (i, j), o in out.items():
            c = o.cpu()
            if not torch.equal(c, host[i]): bad.append((str(dev[i]), str(dev[j]), float((c != host[i]).float().mean()), how))
    for p in pairs:
        o = torch.full((n,), 0x5A5A5A5A, dtype=torch.int32, device=dev[p[1]]); o.copy_(src[p[0]]); look({p: o}, "alone"); del o
    for _ in range(rounds):
        out = {p: torch.full((n,), 0x5A5A5A5A, dtype=torch.int32, device=dev[p[1]]) for p in pairs}
        for d in dev: torch.cuda.synchronize(d)
        for p, o in out.items(): o.copy_(src[p[0]], non_blocking=True)
        for d in dev: torch.cuda.synchronize(d)
        look(out, "all at once")
    return bad


if __name__ == "__main__":
    import socket, time
    t = time.time(); k = torch.cuda.device_count(); b = bad_pairs(); print("P2PCHECK", socket.gethostname(), "cards", k, "PASS" if not b else f"FAIL {b}", f"{time.time() - t:.1f} s", flush=True); sys.exit(3 if b else 0)
