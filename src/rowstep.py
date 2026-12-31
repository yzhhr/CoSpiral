"""Bench harness: the stock learner step (spire.trainstep.MicroStepper) fed with actor rows instead of extracting on the learner.
The rows travel as four more arrays of the step's packed input (same pinned stages, same async copy); the extractor becomes a dict lookup.
install() before the Learner is built, bind(net) after, attach(blk) for every prepared block (an actor's work: done outside the timing)."""
import os, time, weakref, numpy as np, torch
import spire.trainstep as TS
import spire.model as SM
from packrows import PackCodec, RowBatch
S = {"codec": None, "ext": None, "net": None, "rows": {}, "owner": {}, "fill_s": 0.0, "nnz": 0, "cap": 0}
PF, PI = float(os.environ.get("ROW_CAP", "34")), float(os.environ.get("ROW_ICAP", "20"))  # entries per padded token slot


def put(blk, rb, keep=3):
    """attach rows to a block. id() alone is no key: a new block can get the id of a freed one, so its counts array is remembered too (weakly; a SampleBlock takes no weak reference, and every block makes its own counts view)"""
    old = [k for k in S["rows"] if k != id(blk)][-keep:] if keep else []
    S["owner"] = {**{k: S["owner"][k] for k in old if k in S["owner"]}, id(blk): weakref.ref(blk.counts)}; S["rows"] = {**{k: S["rows"][k] for k in old}, id(blk): rb}


def has(blk):
    r = S["owner"].get(id(blk)); return r is not None and r() is blk.counts and id(blk) in S["rows"]


def get(blk):
    """rows of exactly this block, or an error: never the rows of a freed block whose id it got"""
    if not has(blk): raise KeyError("no rows attached to this block")
    rb = S["rows"][id(blk)]
    if len(rb) != len(blk): raise ValueError(f"rows of {len(rb)} samples attached to a block of {len(blk)}")
    return rb


def caps(sh):
    return -(-int(sh.batch * sh.tokens * PF) // 4096) * 4096 + 4096, -(-int(sh.batch * sh.tokens * PI) // 4096) * 4096 + 4096


def install():
    import fk, time
    base_layout, base_fill, real = TS.packed_layout, TS.MicroStepper._fill, fk.FastExtractor
    S["real_ext"], S["base_layout"] = real, base_layout

    def layout(shape, width, draw_k=0, *, random_ban_input=False):
        out, off = base_layout(shape, width, draw_k, random_ban_input=random_ban_input)
        for k, (shp, dt) in S["spec"](shape, *caps(shape)).items():
            dt = {np.int32: torch.int32, np.uint16: torch.int16, np.int16: torch.int16, np.bool_: torch.bool}[dt]; n = int(np.prod(shp))
            out[k] = (off, shp, dt); off += -(-n * torch.empty((), dtype=dt).element_size() // 64) * 64
        return out, off
    TS.packed_layout = layout

    class Given:
        def __init__(self, *a, **k): pass

        def __call__(self, v, *a):
            return {k: (v[k].view(torch.bfloat16) if k == "kval_f" else v[k]) for k in v if k[:2] == "k_" or k[:4] in ("kadr", "kval")}
    fk.FastExtractor = Given

    def fill(self, st, blk, idx, shape, pf_rows, pi_rows, crit_rows):
        base_fill(self, st, blk, idx, shape, pf_rows, pi_rows, crit_rows); t = time.perf_counter()
        rb = get(blk); a = st.arr
        o = {k: (a[k].view(np.uint16) if k == "kval_f" else a[k]) for k in a if k[:2] == "k_" or k[:4] in ("kadr", "kval")}
        S["codec"].collate_c(rb, idx, shape, o)
        S["fill_s"] += time.perf_counter() - t; S["nnz"] += int(rb.n[idx, 0].sum()); S["cap"] += len(a["kadr_f"])
    TS.MicroStepper._fill = fill


def bind(net, tok):
    S["net"], S["tok"], S["codec"] = net, tok, PackCodec(net.front); S["spec"] = S["codec"].spec
    S["ext"] = S["real_ext"](net, compile=False, triton_dp=False, core="eager")


def _disk(blk):
    """file of this block's rows under BENCH_ROWCACHE (rows are the actor's work and not timed; merging the seats of one update takes minutes in a bench)"""
    d = os.environ.get("BENCH_ROWCACHE")
    if not d: return None
    import hashlib; os.makedirs(d, exist_ok=True); h = hashlib.sha1()
    for x in (blk.counts, blk.edge0, blk.cond): h.update(np.ascontiguousarray(x).tobytes())
    return f"{d}/r1-{S['codec'].version}-seats{os.environ.get('BENCH_SEATS', '0')}-{len(blk)}-{h.hexdigest()[:16]}.rows"


@torch.no_grad()
def attach(blk, cache=None, key=None):
    if cache is not None and key in cache and len(cache[key]) == len(blk):
        put(blk, cache[key]); return
    fn = _disk(blk)
    if fn and os.path.exists(fn):
        import rowwire; t = time.perf_counter(); rb = rowwire.decode_many([open(fn, "rb").read()], 1); print("ROWCACHE", os.path.basename(fn), len(rb), "kid rows", int(rb.n[:, 5].sum()), "s %.1f" % (time.perf_counter() - t), flush=True)
    elif os.environ.get("BENCH_SEATS") == "1":  # rows of decisions with several acting seats, merged (dumps hold no per-seat frames: the TEAM frame seen from each seat; real per-seat frames add about twice as many kid rows)
        import perseat, json
        P = S.get("packer") or S.setdefault("packer", perseat.Packer(S["net"], S["tok"], S["codec"], S["ext"])); perseat.STATS.clear(); rb = perseat.Packer.rows(P, blk)
        print("SEATS", json.dumps({str(k): v for k, v in perseat.STATS.items() if k[0] != "not covered"}), "uncovered", sum(v for k, v in perseat.STATS.items() if k[0] == "not covered"), json.dumps({str(k[1:]): v for k, v in perseat.STATS.items() if k[0] == "not covered"}), "kid rows", int(rb.n[:, 5].sum()), flush=True)
    else: rb = rows_of(S["net"], S["tok"], S["tok"].bucket_of, S["codec"], S["ext"], blk)
    if fn and not os.path.exists(fn):
        import rowwire; b = rowwire.encode(rb); open(f"{fn}.{os.getpid()}", "wb").write(b); os.replace(f"{fn}.{os.getpid()}", fn)
    put(blk, rb)
    if cache is not None: cache[key] = rb


@torch.no_grad()
def rows_of(net, tok, bucket_of, codec, ext, blk):
    """packed records of a SampleBlock, made on net's device (actor export of a whole segment; learner fallback)"""
    T, layout = bucket_of(blk.counts[:, 0]), S.get("base_layout") or SM.packed_layout; parts, order = [], []
    for t in np.unique(T):
        ix = np.flatnonzero(T == t); B = max(8, 49152 // int(t))
        for j in range(0, len(ix), B):
            i = ix[j:j + B]; sh = tok.shape_block(blk, i); lay, nb = layout(sh, tok.width, random_ban_input=True); dev = next(net.parameters()).device
            buf = torch.zeros(nb, dtype=torch.uint8); tok.collate_block_into(blk, i, sh, {k: v.numpy() for k, v in SM.packed_views(buf, lay).items()})
            v = SM.packed_views(buf.to(dev), lay)
            with torch.autocast(dev.type, dtype=torch.bfloat16, cache_enabled=False): parts.append(codec.rows(net.front.pack(net, v, net.front.mech_from_pre(v, ext(v))), blk.counts[i], blk.edge0[i + 1] - blk.edge0[i], sh))
            order.append(i)
    rb = RowBatch.concat(parts); inv = np.empty(len(blk), np.int64); inv[np.concatenate(order)] = np.arange(len(blk)); return rb.take(inv)
