"""Main-run net (front end v2 + fused SwiGLU trunk) in the RL code, as patches installed after rldist.patches.apply (own copy of rldist only).
rl.json: "v2": {"spec": archs spec, "warm": N}.
  every process: spire.train.build_net builds the spec
  actor: a finished segment gets the packed rows of its samples (one GPU pass per segment), carried as one more array of the blob
  learner: fused trunk, flat step (rowflat); rows come from the segments, samples without valid rows are packed here (counted, never dropped)
  first N updates: only the value / auxiliary heads step (critic warm-up on real returns, policy fixed: heldstep.py); then the other weights start with zero moments and a ramped rate"""
import threading, importlib, json, os, sys, time
import numpy as np
C = dict(seg=0, with_rows=0, fallback=0, row_bytes=0, blob_bytes=0, pack_s=0.0, enc_s=0.0, dec_s=0.0)
DEC_THREADS = int(os.environ.get("RL_V2_DEC_THREADS", "8"))
VALUE = ("value_head.", "val_dist.", "aux_head.")


def install(opts):
    import rlnet
    v2 = opts["v2"]; role = os.environ.get("RL_V2_ROLE") or ("learner" if os.environ.get("RL_MEGA_ROLE") == "learner" else "actor" if os.environ.get("RL_MEGA_ROLE") == "actor" else "plain")
    rlnet.install(v2["spec"])
    if role == "learner": _learner(v2)
    if role == "init": _fused_build()
    if role == "actor": _actor(v2)
    print(f"[v2] role {role}", flush=True)


def _fused_build():
    import spire.train as T, frontv2, trunk32
    b = T.build_net
    def build(cfg, tok, catalog):
        import torch
        net = b(cfg, tok, catalog)
        return frontv2.fuse(net, trunk32.trunk_cls(net))
    T.build_net = build


# ------------------------------------------------------------------ segments with rows
def add_rows(header, arrays, blob):
    """(header, arrays) of ipc.encode_segment + one array "x_rows" """
    from spire import ipc
    (n,) = ipc._U32.unpack_from(header, 0); head = json.loads(bytes(header[4:4 + n])); a = np.frombuffer(blob, np.uint8)
    head["arrays"].append(["x_rows", a.dtype.str, [len(a)], sum(ipc._pad(x.nbytes) for x in arrays)])
    hj = json.dumps(head, separators=(",", ":")).encode(); h = ipc._U32.pack(len(hj)) + hj
    return h + b"\0" * (ipc._pad(len(h)) - len(h)), [*arrays, a]


def rows_in(blob):
    from spire import ipc
    mv = memoryview(blob); (n,) = ipc._U32.unpack_from(mv, 0); head = json.loads(bytes(mv[4:4 + n])); base = ipc._pad(4 + n)
    for name, dt, shape, off in head["arrays"]:
        if name == "x_rows": return mv[base + off:base + off + shape[0]]
    return None


def _actor(v2):
    import spire.actor as A, spire.ipc as ipc, rowstep, rowwire, thin
    from spire.tokenize import SampleBlock
    from packrows import PackCodec
    import actorctl, spire.learner as L
    import shaping, spire.rollout as RO; shaping.install_actor(RO)
    actorctl.install_actor(L, A); st = {}; init, enc = A.TorchPolicy.__init__, ipc.encode_segment

    def init2(self, net, tok, *a, **k):
        init(self, net, tok, *a, **k)
        if hasattr(net, "front") and "net" not in st:
            import fk
            st.update(net=net, tok=tok, codec=PackCodec(net.front), ext=fk.FastExtractor(net, compile=False, triton_dp=False, core="eager"))
    A.TorchPolicy.__init__ = init2

    def encode(seg):
        h, arr = enc(seg)
        if st and len(seg):
            t = time.perf_counter(); blk = seg.samples if isinstance(seg.samples, SampleBlock) else SampleBlock.from_samples(list(seg.samples))
            rb = rowstep.rows_of(st["net"], st["tok"], st["tok"].bucket_of, st["codec"], st["ext"], blk); t1 = time.perf_counter(); b = rowwire.encode(rb)
            C["pack_s"] += t1 - t; C["enc_s"] += time.perf_counter() - t1; C["seg"] += 1; C["with_rows"] += len(rb); C["row_bytes"] += len(b); C["blob_bytes"] += sum(x.nbytes for x in arr); h, arr = add_rows(h, arr, b)
            if v2.get("thin") and C["seg"] % thin.FULL_EVERY:
                if rb.version == v2.get("row_version"): h, arr = thin.cut(h, arr, rb.has, thin.slots(st["tok"].layout)); C["thin"] = C.get("thin", 0) + len(rb)
                elif C["seg"] == 1: print(f"[v2] ALARM row version {rb.version}, the learner expects {v2.get('row_version')}: full segments are sent", flush=True)
            C["sent_bytes"] = C.get("sent_bytes", 0) + sum(x.nbytes for x in arr)
            if C["seg"] % 50 == 1: print("[v2] actor " + json.dumps({k: round(x, 2) for k, x in C.items()}), flush=True)
        return h, arr
    ipc.encode_segment = encode


def splice(rb, new, miss):
    """RowBatch.concat([rb, new]).take(order) for "sample miss[i] of rb becomes sample i of new" (miss rising): whole runs are copied between the few new samples. take() builds an index of every entry of the batch: slow for a few samples"""
    from packrows import PARTS, RowBatch
    v = {b.version for b in (rb, new) if b.has.any()}; assert len(v) <= 1, "mixed feature versions"
    miss = np.asarray(miss, np.int64); assert len(miss) == len(new) and (np.diff(miss) > 0).all()

    def cut(x, c, y, d):
        e = np.cumsum(c); a, b = (e - c)[miss], e[miss]; h = np.concatenate([[0], np.cumsum(d)]); p, z = [], 0
        for i in range(len(miss)): p += [x[z:a[i]], y[h[i]:h[i + 1]]]; z = b[i]
        return np.concatenate([*p, x[z:]])
    n, has = rb.n.copy(), rb.has.copy(); n[miss] = new.n; has[miss] = new.has
    own = None if rb.own is None or new.own is None else cut(rb.own, rb.n[:, 4:8].sum(1), new.own, new.n[:, 4:8].sum(1))
    return RowBatch({q: cut(rb.a[q], rb.n[:, j], new.a[q], new.n[:, j]) for j, q in enumerate(PARTS)}, n, has, next(iter(v), rb.version), own)


def fill_missing(rb, blk, pack, C, aside=None, segments=None):
    """samples an actor marked has=False (sent without rows): their rows are made here from the raw sample, everything else is kept"""
    miss = np.flatnonzero(~np.asarray(rb.has, bool))
    if not len(miss): return rb
    from spire.tokenize import SampleBlock
    from packrows import RowBatch
    at, parts = (np.zeros(0, np.int64), []) if aside is None else aside.collect(segments, miss, rb.version); left = miss[~np.isin(miss, at)]
    if len(left): parts.append(pack(SampleBlock.from_samples([blk[int(i)] for i in left]))); at = np.concatenate([at, left]); C["late"] = C.get("late", 0) + len(left)
    new = RowBatch.concat(parts) if len(parts) > 1 else parts[0]
    if (np.diff(at) < 0).any(): new = new.take(np.argsort(at, kind="stable"))
    C["fallback"] += len(miss); C["with_rows"] -= len(miss); C["missing"] = C.get("missing", 0) + len(miss)
    return splice(rb, new, miss)


def check_links(device, others):
    """a learner on several cards starts only where card-to-card copies arrive intact; the weights themselves travel that way"""
    from spire.replica import normalize_replica_devices
    rd = normalize_replica_devices(others)
    if not rd: return
    import p2p_check, socket, torch
    dev = [torch.device(device or "cuda:0"), *map(torch.device, rd)]; dev = [d if d.index is not None else torch.device(d.type, 0) for d in dev]
    bad = p2p_check.bad_pairs(dev); torch.cuda.empty_cache(); print("P2PCHECK", socket.gethostname(), "cards", len(dev), f"FAIL {bad}" if bad else "PASS", flush=True)
    if bad: raise RuntimeError(f"P2PCHECK failed on {socket.gethostname()}: card-to-card copies are corrupted, do not train on this machine: {bad[:4]}")


def _trunk_scale():
    """the learner's net gets the buffer that hotctl writes (value_trunk, aux_trunk). Not persistent: checkpoints and published weights do not change; a copy of the net on another card has its own"""
    import spire.train as T
    b = T.build_net
    def build(cfg, tok, catalog):
        import torch
        net = b(cfg, tok, catalog); net.register_buffer("trunk_scale", torch.ones(2, device=next(net.parameters()).device), persistent=False); return net
    T.build_net = build


def _learner(v2):
    cards = int(os.environ.get("RL_CARDS", v2.get("cards", 1)))  # set by the launch script together with learner_node --replicas
    if cards > 1: os.environ.setdefault("FLAT_NCAP", "69632")  # read when rowflat is imported
    import spire.learner as L, spire.ipc as ipc, spire.jointseat as J, rowflat, rowwire, asyncpub, thin
    from packrows import RowBatch
    from spire.tokenize import SampleBlock
    import stalestats, actorctl, advnorm, maxprob, aside; _fused_build(); _trunk_scale(); rowflat.install(L); asyncpub.install(L); stalestats.install(L); actorctl.install_learner(L); advnorm.install(L); maxprob.install(L); dec = ipc.decode_segment; S = rowflat.S

    def decode(blob):
        seg = thin.decode(blob) if thin.is_thin(blob) else dec(blob); b = rows_in(blob); seg.__dict__["rows"] = None if b is None else bytes(b)  # decoded with the whole batch (block2)
        if b is not None and S.get("aside") is not None:
            w = sorted(seg.samples.whole) if isinstance(seg.samples, thin.ThinBlock) else np.flatnonzero(~rowwire.decode(seg.__dict__["rows"]).has)  # full segments are rare
            if len(w): S["aside"].put(seg, w)
        return seg
    ipc.decode_segment = decode
    from spire.replica import normalize_replica_devices as normalize
    init, block, sched = L.Learner.__init__, L.Learner._block, L.lr_at

    def init2(self, *a, **k):
        rd = normalize(k.get("replica_device")); assert (cards > 1) == bool(rd), f"RL_CARDS={cards} but the learner has {1 + len(rd or ())} cards: set both in the launch script"
        check_links(k.get("device"), k.get("replica_device")); init(self, *a, **k)
        if self.stepper is not None: rowflat.bind(self.model, self.tokenizer)
        S["thin_slots"] = thin.slots(self.tokenizer.layout)
        if os.environ.get("RL_ASIDE", "1") == "1": S["aside"] = aside.Aside(lambda x: _pack(SampleBlock.from_samples(x)), C); aside.install_ring(C)
        if v2.get("thin"):
            assert not self.cfg.recompute_values, "thin segments carry no bootstrap samples: ppo.recompute_values must be off"
            assert v2.get("row_version") == S["codec"].version, f"rl.json v2.row_version {v2.get('row_version')} is not this learner's {S['codec'].version}"
        if type(self.publisher) is L.FileWeightPublisher:
            import atexit
            self.publisher = asyncpub.AsyncPublisher(self.publisher); atexit.register(self.publisher.flush)
    import anchor, hotctl, spire.train as T
    import shaping; shaping.install_learner(L); importlib.import_module("multicard" if cards > 1 else "boundary").install(L, T); anchor.install(L, v2); hotctl.install(L, T); save0 = L.Learner.save

    def save(self, path, *, extra=None):
        # spire.train passes the run's metadata (tokenizer, ...), without which a checkpoint cannot be resumed; hotctl's own saves do not have it
        if extra is None: extra = self.__dict__.get("_v2_extra")
        else: self._v2_extra = dict(extra)
        h = self.__dict__.get("hot"); return save0(self, path, extra={**(extra or {}), **({"hot": dict(seq=h.seq, set=h.now)} if h else {}), **({"v2_warm_done": 1, "v2_rel": self.__dict__.get("_v2_rel")} if self.__dict__.get("_v2_warm_done") else {})})
    L.Learner.save = save; load0 = L.Learner.load

    def load(self, *a, **k):  # the end of the value warm-up travels in the checkpoint: RUN/V2_WARM_DONE stays on the node the learner ran on
        x = load0(self, *a, **k)
        if isinstance(x, dict) and x: self._v2_extra = {q: y for q, y in x.items() if q not in ("hot", "v2_warm_done", "v2_rel")}
        if isinstance(x, dict) and x.get("v2_warm_done"): self._v2_warm_done = True; self._v2_rel = x.get("v2_rel"); print("[v2] value warm-up was over in this checkpoint: the policy trains", flush=True)
        if v2.get("head"): from heldstep import load_heads; load_heads(self, VALUE, v2["head"])
        return x
    L.Learner.load = load
    L.Learner.__init__ = init2

    def block2(self, segments):
        blk = thin.concat([s.samples for s in segments], S["thin_slots"]) if any(isinstance(s.samples, thin.ThinBlock) for s in segments) else block(self, segments); assert blk is not None, "the flat step needs SampleBlock segments"
        t = time.perf_counter(); ver = S["codec"].version; rs = [getattr(s, "rows", None) for s in segments]; hd = [None if r is None else rowwire.head(r) for r in rs]
        ok = np.array([h is not None and h[3] == ver and h[0] == len(s) for h, s in zip(hd, segments)]); good = [r for r, o in zip(rs, ok) if o]; parts = [rowwire.decode_many(good, DEC_THREADS)] if good else []; C["dec_s"] += time.perf_counter() - t
        for i, s in enumerate(segments):
            if not ok[i]: C["version" if hd[i] is not None else "no_rows"] = C.get("version" if hd[i] is not None else "no_rows", 0) + len(s); parts.append(_pack(s.samples)); C["fallback"] += len(s)
            else: C["with_rows"] += len(s)
        rb = RowBatch.concat(parts) if len(parts) > 1 else parts[0]
        if not ok.all():  # decoded segments came first: back to segment order
            ln = np.array([len(s) for s in segments]); o = np.concatenate([np.flatnonzero(ok), np.flatnonzero(~ok)]); st = np.empty(len(ln), np.int64); st[o] = np.cumsum(ln[o]) - ln[o]; rb = rb.take(np.concatenate([np.arange(a, a + k) for a, k in zip(st, ln)]))
        rb = fill_missing(rb, blk, _pack, C, S.get("aside"), segments)
        cn = np.asarray(blk.counts); assert np.array_equal(rb.n[:, [4, 6, 7]], cn[:, [0, 2, 3]]) and (rb.n[:, 5] >= cn[:, 1]).all(), "rows of other samples"  # acting seats add kid rows
        import rowstep; rowstep.put(blk, rb)
        C["seg"] += len(segments)
        print("[v2] learner " + json.dumps({k: round(x, 2) for k, x in C.items()}), flush=True); return blk

    pack_lock = threading.Lock()  # the side thread and the preparation share one extractor

    def _pack(samples):
        with pack_lock: return rowflat.rowstep.rows_of(S["net"], S["tok"], S["bucket_of"], S["codec"], S["ext"], samples)
    L.Learner._block = block2
    ext = J.extend_batch

    def extend(rb, blk, segments):
        r, b, g = ext(rb, blk, segments); assert b is blk, "seat-view siblings carry no rows yet (TEAM view only)"
        return r, b, g
    J.extend_batch = extend
    warm, goal, least = int(v2.get("warm", 0)), v2.get("warm_r2"), int(v2.get("warm_min", 2))  # at most `warm` updates; over earlier once the critic's r2 on fresh data is >= warm_r2 twice in a row
    band = None
    if v2.get("warm_band") is not None:  # value - played return per role and floor band (critband.py): logged every update; with warm > 0 it is what ends the warm-up
        import critband, rowstep as _rs
        clock = critband.Clock(float(v2.get("warm_alert_min", 30)), float(v2.get("warm_again_min", 10))); band = critband.Band(**v2["warm_band"]); goal = None; up1 = L.Learner.update_prepared

        def targets(rb):
            """per player count: [mean(value target - value the actor stored), mean target, samples]: a steady offset here is what bootstrapping multiplies"""
            out = {}
            for k in range(1, 5):
                q = rb.n_seats == k; c = int(q.sum())
                if c: r = rb.returns[q].astype(np.float64); out[str(k)] = [round(float((r - rb.values[q]).mean()), 5), round(float(r.mean()), 4), c]
            return out

        def banded(self, prepared):
            try:  # a measurement: an error is reported and keeps the gate shut, it never ends the learner
                f = critband.floors(_rs.get(prepared.blk))
                if not band.names: band.names.update({int(i): n for n, i in self.tokenizer.vocab.categories["character"].index.items()})
                if f is None: print("[v2] ALARM no floor column for this row version: critic offsets are not measured", flush=True)
                else: band.add(prepared.segments, f)
            except Exception as x: print(f"[v2] ALARM critic offsets not measured in this update: {type(x).__name__}: {x}", flush=True)
            m = up1(self, prepared)
            try: b = band.metrics(); b['target'] = targets(prepared.rb)
            except Exception as x: b = dict(error=f"{type(x).__name__}: {x}"[:200])
            b["held"] = bool(warm) and not self.__dict__.get("_v2_warm_done"); hs = self.__dict__.get("_v2_hs"); b["step"] = None if hs is None else dict(mode=hs.mode, rate=round(hs.f, 3), steps=hs.steps, **(dict(checked=hs.checked, differ=hs.differ) if hs.check else {}), moved=self.__dict__.get("_v2_moved", 0)); m["critband"] = b
            if isinstance(m.get("stepper"), dict): m["stepper"] = dict(m["stepper"], critband=b)
            return m
        L.Learner.update_prepared = banded
    def released(self, now=None):
        """the end of the warm-up survives a restart: RUN/V2_WARM_DONE holds the update it happened at (a run that went back before it warms up again)"""
        p = os.path.join(getattr(self.__dict__.get("hot"), "dir", None) or ".", "V2_WARM_DONE")
        if now is not None:
            with open(p, "w") as h: h.write(str(now))
        if not self.__dict__.get("_v2_warm_done") and os.path.exists(p): q = open(p).read().strip(); self._v2_warm_done = q.isdigit() and self.updates >= int(q); self._v2_rel = int(q) if q.isdigit() else None
        return bool(self.__dict__.get("_v2_warm_done"))
    if warm:
        opt0, pub0 = L.Learner.update_prepared, L.Learner.publish

        def hold(self):
            import torch
            keep = getattr(self, "_v2_keep", None)
            if keep:
                with torch.no_grad():
                    bad = torch.stack([(p != keep[n]).any() for n, p in self.model.named_parameters() if n in keep]).sum().item()
                    if bad: print(f"[v2] ALARM {bad} held tensors moved inside the update; put back", flush=True)
                    self._v2_moved = self.__dict__.get("_v2_moved", 0) + bad
                    for net in (self.model.named_parameters(), zip([n for n, _ in self.model.named_parameters()], self.ema.parameters())):
                        for n, p in net:
                            if n in keep: p.copy_(keep[n])

        def hold_ema(self):
            import torch
            with torch.no_grad():
                for (n, p), e in zip(self.model.named_parameters(), self.ema.parameters()):
                    if not n.startswith(VALUE): e.copy_(p)

        def publish(self): hold(self); return pub0(self)  # update_prepared publishes before it returns
        L.Learner.publish = publish

        def update(self, prepared):
            hs = self.__dict__.get("_v2_hs")
            if hs is None:
                from heldstep import HeldStep
                hs = self._v2_hs = HeldStep(self, VALUE, v2.get("warm_ramp", 30))
            """updates < warm: only the value / auxiliary heads step"""
            if (released(self) if band is not None else self.updates >= warm or self.__dict__.get("_v2_warm_done")):
                rel = self.__dict__.get("_v2_rel"); hs.set(self, False, 1.0 if rel is None else min(1.0, (self.updates - rel + 1) / hs.ramp)); return opt0(self, prepared)
            if not hs.zeroed:  # first held update of this process: the average of a held weight is that weight
                hold_ema(self)
            hs.set(self, True)
            self._v2_keep = {n: p.detach().clone() for n, p in self.model.named_parameters() if not n.startswith(VALUE)}
            m = opt0(self, prepared); hold(self); self._v2_keep = None
            if self.replica is not None: self.replica.copy_from(self.model)  # hold() changed card 0 only
            print(f"[v2] value warm-up {self.updates}/{warm}: policy weights held, critic {json.dumps(m.get('critic'))}", flush=True)
            if band is not None:
                t = band.table(); ok, bad = band.good(t); force = bool((getattr(self.__dict__.get("hot"), "now", None) or {}).get("warm_release"))
                if (ok and self.updates >= least) or force: released(self, self.updates); self._v2_warm_done = True; self._v2_rel = self.updates; print(f"[v2] value warm-up over at update {self.updates}" + (" (forced)" if force and not ok else ""), flush=True)
                else:
                    late = clock.tick(time.monotonic())
                    if late is not None: b = f"value warm-up runs for {late:.0f} min and the policy is still held: {band.verdict(t)}. hot setting warm_release=1 ends it"; print("[v2] ALERT " + b, flush=True); (m.get("critband") or {}).update(alert=b)
            if goal is not None:  # measured with the values the actors stored: weights of an earlier update, so the critic is at least this good
                q = m.get("critic", {}).get("r2", -1e9); self._v2_warm_ok = self.__dict__.get("_v2_warm_ok", 0) + 1 if q >= float(goal) else 0
                if self._v2_warm_ok >= 2 and self.updates >= least: self._v2_warm_done = True; self._v2_rel = self.updates; print(f"[v2] value warm-up over at update {self.updates}: r2 {q}", flush=True)
                elif self.updates >= warm: print(f"[v2] WARNING value warm-up ended at its limit {warm} with r2 {q} < {goal}", flush=True)
            return m
        L.Learner.update_prepared = update
    import muon; muon.install(L)
    import fclearn; fclearn.install(L)
    import r2guard; r2guard.install(L, T)  # last: its wrappers are the outermost
