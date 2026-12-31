"""Flat learner step: spire.trainstep.MicroStepper on packed actor rows, no padded grid and no raw rows, trunk = fused_trunk.py.
Micro-batches are filled to a token budget (NCAP) from the length-sorted minibatch; a joint decision's seat rows are never split. A capacity
that is too small grows (a new capture), rows are never dropped. install(learner module) before the Learner is built, bind(...) after."""
import os, threading, time
from dataclasses import dataclass, astuple
import numpy as np, torch
import spire.trainstep as TS
import spire.model as SM
from spire.tokenize import BatchShape
import rowstep, lean
from packrows import PackCodec
S = rowstep.S
S.update(owner=None, tokens=0, slots=0, micros=0, grown=0, seqs=0, fills={})
import aside
LOCK = threading.Lock()  # counters: cards fill in parallel threads
NCAP, STEP = int(os.environ.get("FLAT_NCAP", "65536")), int(os.environ.get("FLAT_STEP", "4096"))
TS_ = np.array([64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 4096, 8192])  # longest sample of a piece: masks and the attention loop bound; late co-op states pass 384
HEAD = float(os.environ.get("FLAT_HEAD", "1.12"))
LEAN = os.environ.get("FRONT_LEAN", "1") == "1"  # lean.py inputs: distinct var rows, sorted sums


@dataclass(frozen=True)
class FlatShape(BatchShape):
    nt: int = 0  # token rows
    na: int = 0  # action rows
    nf: int = 0  # scalar entries
    ni: int = 0  # id entries
    ncap: int = 0  # the trunk's row capacity this shape belongs to (key only)
    nx: int = 0  # extra per-decision rows, one per acting seat of decisions with several
    nu: int = 0  # distinct var rows (lean front end)

    def fits(self, o):
        return all(x >= y for x, y in zip(astuple(self), astuple(o)))


def micros(mb, length, owner=None):
    """[(T, indices)]: minibatch sorted by length (longest first), cut into the fewest pieces of about equal token count, each <= NCAP"""
    mb = np.asarray(mb, np.int64); n = length[mb].astype(np.int64)
    if owner is None: key = n; order = np.argsort(-n, kind="stable"); own = None
    else:
        ow = owner[mb]; g = np.zeros(int(owner.max()) + 1, np.int64); np.maximum.at(g, ow, n); order = np.lexsort((mb, ow, -g[ow])); own = ow[order]
    ix, n = mb[order], n[order]; tot = int(n.sum()); k = -(-tot * 1000 // (NCAP * 992)); cum = np.cumsum(n); out = []; lo = 0
    for j in range(1, int(k) + 1):
        hi = len(ix) if j == k else int(np.searchsorted(cum, tot * j / k, side="right"))
        while own is not None and lo < hi < len(ix) and own[hi] == own[hi - 1]: hi -= 1
        while hi > lo and cum[hi - 1] - (cum[lo - 1] if lo else 0) > NCAP: hi -= 1  # a group moved over: goes to the next piece
        while own is not None and lo < hi < len(ix) and own[hi] == own[hi - 1]: hi -= 1
        if hi > lo: out.append((int(TS_[np.searchsorted(TS_, n[lo:hi].max())]), ix[lo:hi])); lo = hi
    if lo < len(ix): out += micros(ix[lo:], length, owner)
    return out


class _Tok:
    """the stepper's tokenizer: natural sizes come from the packed records"""
    def __init__(self, tok): self._t = tok
    def __getattr__(self, k): return getattr(self._t, k)

    def shape_block(self, blk, idx):
        n = rowstep.get(blk).n[np.asarray(idx, np.int64)]; s = n.sum(0); m = n.max(0)
        return FlatShape(len(idx), int(TS_[np.searchsorted(TS_, m[4])]), int(m[7]), int(s[5]), int(s[6]), int(s[8]), 0, int(s[4]), int(s[7]), int(s[0]), int(s[2]) + (0 if blk.ban_cards is None else 2 * int((np.asarray(blk.ban_cards)[np.asarray(idx, np.int64)] > 0).sum())), 0, int(s[9]), _uid(S["rows"][id(blk)], idx)[1] if LEAN else 0)


def _uid(rb, idx):
    """lean.uid, remembered for the last few index arrays (shape lookup, then the fill)"""
    c = S.setdefault("uids", [])
    for a, i, u in c:
        if a is rb and i is idx: return u
    u = lean.uid(rb, idx); S["uids"] = c[-7:] + [(rb, idx, u)]; return u


ROUND = (32, 1, 8, 1024, 512, 1024, 1, 1, 512, 8192, 8192, 1, 64, 512)


def _need(nat, h=HEAD):
    up = lambda v, a: -(-int(v) // a) * a  # noqa: E731
    v = list(astuple(nat)); nt = min(up(v[7] + 1, STEP), max(NCAP, up(v[7], STEP)))
    w = [up(x * (h if i in (0, 3, 4, 5, 8, 9, 10, 12, 13) else 1) + (1 if i == 0 else 0), a) for i, (x, a) in enumerate(zip(v, ROUND))]; w[1], w[7], w[11] = v[1], nt, nt
    w[6] = 0; w[3], w[4], w[5], w[12], w[13] = max(w[3], 64), max(w[4], 64), max(w[5], 64), max(w[12], 64), max(w[13], 64)
    return FlatShape(*w)


def _fits(cur, nat): return cur is not None and cur.batch > nat.batch and cur.fits(nat)


def shape_for(self, nat, cap=0):
    need = _need(nat); key = (need.tokens, need.nt); sig = [NCAP, STEP, HEAD]
    if not getattr(self, "_known", False): self._known = True; [self._caps.setdefault(k, v) for k, v in aside.shapes_load(sig, FlatShape).items()]
    cur = self._caps.get(key)
    if _fits(cur, nat): return cur
    if cur is not None:
        old = self._res.pop(cur, None); S["grown"] += 1
        # the first dropped graph of every card stays alive: if it was the card's only one, its capture pool would have no user and the next capture dies in the allocator (use_count > 0)
        if old is not None and old.graphs and getattr(self, "_keep_graph", None) is None: self._keep_graph = old
        need = FlatShape(*(max(x, y) for x, y in zip(astuple(cur), astuple(_need(nat, HEAD * 1.1)))))
    self._caps[key] = need; aside.shapes_note(sig, key, need)
    return need


def _look(self, blk, idx):
    nat = self.tok.shape_block(blk, idx); n = _need(nat); cur = self._caps.get((n.tokens, n.nt))
    return cur if _fits(cur, nat) else None


def already_captured(self, blk, idx, bucket):
    sh = _look(self, blk, idx); r = None if sh is None else self._res.get(sh)
    return r is not None and self.tempered in r.graphs


def prepack(self, blk, idx, pf, pi, bucket):
    sh = _look(self, blk, idx); r = None if sh is None else self._res.get(sh)
    if r is None or r.consumed is None or self.copy_stream is None or self.shared_input: return
    slot = r.stages[r.k]
    if slot.prepared_for is not None or (slot.event is not None and not slot.event.query()): return
    self._fill(slot, blk, idx, sh, pf[idx], pi[idx], None); self._upload(r, slot, self.copy_stream); slot.prepared_for = idx


DT = {np.int32: torch.int32, np.uint16: torch.int16, np.int16: torch.int16, np.bool_: torch.bool, np.float32: torch.float32}
SKIP = ("f_f2p", "f_p2f")  # only the padded attention of the reference trunk reads these


def layout(shape, width, draw_k=0, *, random_ban_input=False):
    base = SM.batch_field_shapes(shape, width, draw_k, random_ban_input=random_ban_input); dts = dict(SM.BATCH_FIELDS); out, off = {}, 0
    def add(k, shp, dt):
        nonlocal off
        out[k] = (off, tuple(shp), dt); off += -(-int(np.prod(shp)) * torch.empty((), dtype=dt).element_size() // 64) * 64
    for k in ("cond", "history", "tok_mask", "act_mask", "kid_mask", "var_mask"): add(k, base[k], dts[k])
    if random_ban_input: add("ban_card_ids", base["ban_card_ids"], torch.int16)
    add("a_key", (shape.batch, shape.actions), torch.int64)
    sp = lean.spec(S["codec"], shape, shape.nf, shape.ni, (shape.nt, shape.na), shape.nu) if LEAN else S["codec"].spec(shape, shape.nf, shape.ni, flat=(shape.nt, shape.na))
    for k, (shp, dt) in sp.items():
        if k not in SKIP or not S["fused"]: add(k, shp, DT[dt])
    return out, off


def fill_inputs(blk, rb, idx, sh, a, verb_slot, exclude_discard):
    """everything the policy, the heads and the loss read, for samples idx, into the (pinned) arrays a"""
    uidx = idx; idx = np.asarray(idx, np.int64); b, n = len(idx), rb.n[idx]
    for k in ("cond", "history"): a[k][:b] = getattr(blk, k)[idx]; a[k][b:] = 0
    if "ban_card_ids" in a: a["ban_card_ids"][:b] = blk.ban_cards[idx] if blk.ban_cards is not None else 0; a["ban_card_ids"][b:] = 0
    c = np.zeros((sh.batch, 4), np.int64); c[:b] = n[:, 4:8]
    a["tok_mask"][:] = np.arange(sh.tokens) < c[:, :1]; a["tok_mask"][b:, 0] = True
    am = np.arange(sh.actions) < c[:, 3:]; a["act_mask"][:] = am
    a["kid_mask"][:] = np.arange(sh.kids) < c[:, 1].sum(); a["var_mask"][:] = np.arange(sh.vars) < c[:, 2].sum()
    # exploration "choices" of the action rows: same (first target, verb, third target) = same choice; references are per sample, "none" is shared
    e = blk.row0[idx + 1]; na = c[:b, 3]; sid = np.repeat(np.arange(b), na); r = np.repeat(e - na - (np.cumsum(na) - na), na) + np.arange(len(sid))
    rel = blk.rel[r].astype(np.int64); g = np.where(rel >= 0, rel + sid[:, None] * 8192 + 1, 0); verb = blk.raw[r, verb_slot].astype(np.int64)
    key = (g[:, 0] * 64 + verb) * (sh.batch * 8192 + 2) + g[:, 2]
    if exclude_discard: key = np.where(verb == S["discard"], -2, key)
    a["a_key"][:] = -1; a["a_key"][am] = key
    k = {q: (a[q].view(np.uint16) if q == "kval_f" else a[q]) for q in a if q[:2] in ("k_", "f_") or q[:4] in ("kadr", "kval")}
    for q in SKIP:
        if q not in k: k[q] = S["scratch"].setdefault((q, sh.batch * sh.tokens, sh.nt), np.zeros(sh.nt if q == "f_f2p" else sh.batch * sh.tokens, np.int32))
    if LEAN: lean.collate(S["codec"], rb, idx, sh, k, (sh.nt, sh.na), sh.nu, _uid(rb, uidx), blk)
    else: S["codec"].collate_c(rb, idx, sh, k, flat=(sh.nt, sh.na))


def _fill(self, st, blk, idx, shape, pf_rows, pi_rows, crit_rows):
    t = time.perf_counter(); b = len(idx); rb = rowstep.get(blk)
    if S.get("keep"): S["micro"][shape] = (blk, np.array(idx), np.array(pf_rows), np.array(pi_rows), rb)
    fill_inputs(blk, rb, idx, shape, st.arr, self._choice_verb_slot, self.cfg.exclude_discard_potion_uniform)
    st.pf[:b] = pf_rows; st.pf[:b, TS.C_G0:TS.C_G0 + 4] = TS.local_groups(pf_rows[:, TS.C_G0:TS.C_G0 + 4], np.asarray(idx, np.int64)); st.pf[b:] = 0.0; st.pi[:b] = pi_rows; st.pi[b:] = 0
    with LOCK: S["fill_s"] += time.perf_counter() - t; S["nnz"] += int(rb.n[idx, 0].sum()); S["cap"] += shape.nf; S["tokens"] += int(rb.n[idx, 4].sum()); S["slots"] += shape.nt; S["micros"] += 1; S["seqs"] += b


def install(L):
    """L: spire.learner (its module names are what the update loop calls)"""
    import spire.jointseat as J
    torch._dynamo.config.recompile_limit = 256  # the default 8 counts all cards together (the device is a guard); beyond it a card silently runs uncompiled
    if hasattr(torch._dynamo.config, "accumulated_recompile_limit"): torch._dynamo.config.accumulated_recompile_limit = 2048
    rowstep.install(); S["fused"], S["scratch"] = True, lean.PerThread()
    from spire.schema import Verb
    S["discard"] = int(Verb.DISCARD_POTION)
    M = TS.MicroStepper; TS.packed_layout = layout; M._fill, M.shape_for, M.prepack, M.already_captured = _fill, shape_for, prepack, already_captured
    L.bucket_micros = lambda mb, buckets, cfg: micros(mb, buckets)
    def group(mb, buckets, cfg, groups): return micros(mb, buckets, groups.owner if groups.any else None)
    J.group_micros = group
    TS.batch_choice_keys = lambda batch, slot, *, exclude_discard_potion=False: batch["a_key"]
    init = M.__init__

    def init2(self, model, tokenizer, *a, **k):
        init(self, model, _Tok(tokenizer), *a, **k)
        import frontv2
        kw = dict(dynamic=True, options={"triton.persistent_reductions": False}); H = ("h", "c", "P_act", "post_g", "act_rel", "off", "has", "t0", "asid", "a2f", "take")
        f = torch.compile(lambda x, pre: {q: v for q, v in frontv2.front_stage(model, x, _pre=pre).items() if q in H}, **kw)
        g = torch.compile(lambda x, st, h: frontv2.head_stage(model, x, st, h)[0], **kw)
        pick = lambda v: {q: (v[q].view(torch.bfloat16) if q == "kval_f" else v[q]) for q in v if q[:2] in ("k_", "f_") or q[:4] in ("kadr", "kval")}  # noqa: E731
        def comp(ff, gg):
            def fwd(v):
                mk = S.get("mark")
                if mk is None: st = ff(v, pick(v)); return gg(v, st, frontv2.trunk_stage(model, v, st))
                st = ff(v, pick(v)); mk("front fwd"); st["h"].register_hook(lambda g: mk("trunk bwd")); h = frontv2.trunk_stage(model, v, st); mk("trunk fwd"); h.register_hook(lambda g: mk("head bwd"))
                o = gg(v, st, h); mk("head fwd"); o["logits"].register_hook(lambda g: mk("loss")); return o
            return fwd
        self.fwd = comp(f, g); self._fwd_eager = self._fwd_cold = comp(lambda x, pre: frontv2.front_stage(model, x, _pre=pre), lambda x, st, h: frontv2.head_stage(model, x, st, h)[0])
    M.__init__ = init2


def bind(net, tok):
    """after the Learner exists: its gradient buffers are final; the update loop gets exact lengths instead of padded buckets"""
    b = tok.bucket_of; rowstep.bind(net, tok); S["bucket_of"] = b; tok.bucket_of = lambda n: np.asarray(n, np.int64)
    f = getattr(net, "fused", None)
    if f is not None:
        assert f.flat.grad is not None
        if hasattr(f, "gflat"): f.gflat = f.flat.grad  # older fused_trunk.py: the Learner replaced the buffer it adds to


def attach(blk, cache=None, key=None):
    tok = S["tok"]; own, tok.bucket_of = tok.bucket_of, S["bucket_of"]
    try: rowstep.attach(blk, cache, key)
    finally: tok.bucket_of = own


def split(stepper, top=22):
    """cost of the real stepper body by stage: every kept micro-batch shape runs outside the CUDA graph with a device sync at each stage boundary
    (backward boundaries = gradient hooks), its kernels are taken from a trace and booked on the stage they ran in. ms per micro-batch."""
    import collections, json as J_
    from torch.profiler import profile, ProfilerActivity, record_function
    S["keep"] = False
    for shape, (blk, idx, pf, pi, rb) in sorted(S["micro"].items(), key=lambda x: x[0].tokens):
        if shape not in stepper._res: continue
        rowstep.put(blk, rb); r = stepper._res[shape]; slot = r.stages[0]; torch.cuda.synchronize(); stepper._fill(slot, blk, idx, shape, pf, pi, None); r.dev.copy_(slot.buf); real = int(rb.n[idx, 4].sum())
        def body():
            T_ = [("start", time.perf_counter())]
            def mk(n):
                torch.cuda.synchronize()
                with record_function("STAGE " + n): pass
                T_.append((n, time.perf_counter()))
            S["mark"] = mk; torch.cuda.synchronize(); T_[0] = ("start", time.perf_counter()); stepper._body(r); mk("front bwd + sums"); S["mark"] = None; return T_
        t = collections.defaultdict(list)
        for i in range(8):
            q = body()
            if i >= 3:
                for (_, x), (n, y) in zip(q, q[1:]): t[n].append((y - x) * 1e3)
        wall = {n: round(float(np.median(v)), 2) for n, v in t.items()}
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pr: body()
        f = f"/tmp/split-{os.getpid()}.json"; pr.export_chrome_trace(f); ev = J_.load(open(f)); ev = ev["traceEvents"] if isinstance(ev, dict) else ev; os.unlink(f)
        ms = sorted((e["ts"], e["name"][6:]) for e in ev if e.get("cat") == "user_annotation" and e.get("name", "").startswith("STAGE ")); st = np.array([m[0] for m in ms]); ker = collections.defaultdict(lambda: [0, 0.0]); tot = collections.Counter(); cnt = collections.Counter()
        for e in ev:
            if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
                i = int(np.searchsorted(st, e["ts"])); g = ms[min(i, len(ms) - 1)][1]; k = ker[g, e["name"][:110]]; k[0] += 1; k[1] += e["dur"] / 1e3; tot[g] += e["dur"] / 1e3; cnt[g] += 1
        print("SPLIT", J_.dumps(dict(shape=[shape.batch, shape.tokens, shape.nt], samples=len(idx), real_tokens=real, kid_rows=int(rb.n[idx, 5].sum()), var_rows=int(rb.n[idx, 6].sum()), act_rows=int(rb.n[idx, 7].sum()), nf=int(rb.n[idx, 0].sum()), wall_ms=wall, total_ms=round(sum(wall.values()), 2),
              ns_per_real_token={n: round(v / real * 1e6) for n, v in wall.items()}, kernel_ms={n: round(v, 2) for n, v in tot.items()}, kernels=dict(cnt))), flush=True)
        for g in [n for _, n in ms]:
            for (a, n), (c, d) in sorted(((k, v) for k, v in ker.items() if k[0] == g), key=lambda x: -x[1][1])[:top]: print(f"SPLITK {shape.tokens} | {g} | {d:.3f} ms | {c} | {n}", flush=True)
