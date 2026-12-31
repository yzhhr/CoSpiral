"""Segments of a batch sorted by game before the advantages are computed: a cut finds its continuation whenever both are in the batch (spire.rollout.stitch_joins joins neighbours only).
Live setting sort_games: 1 (default) or 0. It changes the traces, so also the value targets; minibatches still draw single samples at random."""


def key(s): return (s.meta.env_id, s.meta.episode_uid, s.meta.seed_id, s.start)


def on(learner):
    h = learner.__dict__.get("hot"); return bool((getattr(h, "now", None) or {}).get("sort_games", 1))


def joins(segments):
    from spire.rollout import stitch_joins
    return int(stitch_joins(segments).sum())


def install(L):
    prep = L.Learner.prepare

    def prepare(self, segments, *a, **k):
        if not on(self): return prep(self, segments, *a, **k)
        p = prep(self, sorted(segments, key=key), *a, **k); p.joins_arrival = joins(segments); return p  # sorted() is stable
    L.Learner.prepare = prepare
