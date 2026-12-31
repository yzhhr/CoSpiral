"""Learner on several cards. install(L, T) after rowflat.install(L), before the Learner is built, instead of boundary.install:
  exchange  replica_shard: gradient sums and parameter copies without a hub (bit-identical)            RL_SHARD=0: hub
  pieces    a minibatch is cut into a multiple of the card count, so every card gets equal work       RL_PIECES=0: as on one card
  filler    pipe.py: a thread per card fills the next minibatch and the next update's first one        RL_PIPE=0 off, 1 next minibatch, 2 also across updates
Training is unchanged by exchange and filler; pieces changes only which rows share a micro-batch. metrics["multicard"]: what was used in the update."""
import json, os
import numpy as np
K = [1]  # cards, known when the Replica is built


def cut(base, NCAP, TS_):
    def micros(mb, length, owner=None):
        k_ = K[0]
        if k_ == 1: return base(mb, length, owner)
        mb = np.asarray(mb, np.int64); n = length[mb].astype(np.int64); tot = int(n.sum()); k = max(1, -(-(-(-tot * 1000 // (NCAP * 992))) // k_) * k_)
        if owner is None: ix = mb[np.argsort(-n, kind="stable")]; own = None
        else:
            ow = owner[mb]; g = np.zeros(int(owner.max()) + 1, np.int64); np.maximum.at(g, ow, n); o = np.lexsort((mb, ow, -g[ow])); ix, own = mb[o], ow[o]
        n = length[ix].astype(np.int64); cum = np.cumsum(n); cuts = [0]
        for j in range(1, k):
            hi = int(np.searchsorted(cum, tot * j / k, side="right"))
            while own is not None and cuts[-1] < hi < len(ix) and own[hi] == own[hi - 1]: hi -= 1  # a joint decision stays together
            cuts.append(max(hi, cuts[-1]))
        cuts.append(len(ix)); out = []
        for lo, hi in zip(cuts, cuts[1:]):
            if hi <= lo: continue
            if int(cum[hi - 1] - (cum[lo - 1] if lo else 0)) > NCAP: return base(mb, length, owner)  # rare: a group pushed a piece over the capacity
            out.append((int(TS_[np.searchsorted(TS_, n[lo:hi].max())]), ix[lo:hi]))
        return out
    return micros


def install(L, T):
    import rowflat, replica_shard, pipe
    from spire import replica as R
    on = dict(shard=os.environ.get("RL_SHARD", "1") == "1", pieces=os.environ.get("RL_PIECES", "1") == "1", pipe=int(os.environ.get("RL_PIPE", "2"))); rinit = R.Replica.__init__

    def init(self, *a, **k): rinit(self, *a, **k); K[0] = self.n_cards
    R.Replica.__init__ = init
    if on["shard"]: replica_shard.install()
    if on["pieces"]:
        rowflat.micros = cut(rowflat.micros, rowflat.NCAP, rowflat.TS_); as0 = R.Replica.assign
        def assign(self, micros_, *, record=True): return as0(self, [(64, np.arange(64))] * len(micros_), record=record)  # pieces cost the same
        R.Replica.assign = assign
    pipe.install(L, T, on["pipe"]); up = L.Learner.update_prepared

    def started(self):
        """before the first update: say what is really on, and refuse to train without the live settings or the guard (both were once silently off)"""
        h, g = self.__dict__.get("hot"), self.__dict__.get("guard2"); off = os.environ.get("RL_GUARD", "1") == "0"
        print("[start] run directory", os.path.dirname(str(getattr(self, "lr_control_path", "NONE"))), "| live settings", getattr(h, "path", "NONE"), "| guard", json.dumps(g.s) if g is not None else "OFF (RL_GUARD=0)" if off else "NONE",
              "| batch sums every", pipe.SUM["every"], "updates | cards", K[0], "| code", os.path.dirname(os.path.abspath(__file__)), flush=True)
        if h is None or (g is None and not off): raise SystemExit("[start] ALARM live settings or guard missing: refusing to train")

    def update_prepared(self, *a, **k):
        if not self.__dict__.get("_started"): self._started = True; started(self)
        m = up(self, *a, **k); m["multicard"] = dict(cards=K[0], **on, **(pipe.stats() if on["pipe"] else {}), sums={q: pipe.SUM[q] for q in ("updates", "checked", "bad")})
        if isinstance(m.get("stepper"), dict): m["stepper"] = dict(m["stepper"], multicard=m["multicard"])
        return m
    L.Learner.update_prepared = update_prepared; print("[multicard]", on, "token cap", rowflat.NCAP, flush=True)
