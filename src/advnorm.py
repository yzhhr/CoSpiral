"""Advantages normalised separately for every player count, and PPO statistics by player count.
Live setting adv_norm_by_players: 0 (default) leaves the learner's own column untouched: (adv - mean) / (std + 1e-8) over all policy rows of the update batch. 1: the same formula with the mean and
the std of the policy rows of the row's player count, before the batch is cut into minibatches or over the cards; a player count with fewer than MIN_ROWS policy rows keeps the common values.
Live setting adv_norm_floor F (mode 1 only): the divisor is max(own std, F x std of all policy rows), so a player count whose advantages are nearly all noise is not blown up. 0 (default): own std.
Live setting adv_clip C (0, default: off, the column is not touched): the normalised advantages are limited to +-C after the normalisation, not centred again. adv_clip_soft 1: C tanh(a / C) instead of the cut.
stepper.adv_clip: [C, soft] of that batch, and by_players adv_clipped: share of the policy rows with |a| > C, adv_cut: share of the sum of |a| that was taken away.
stepper.adv_norm_floor: the value that batch used; by_players adv_div: the divisor used.
metrics["by_players"] (also in "stepper": spire.train writes only names it knows), in both modes: {"1".."4": {samples, policy_samples, adv_mean, adv_std (raw, policy rows), approx_kl, clip_frac,
entropy, value_loss (trained rows, summed inside the captured step by stalestats.py through the unused column t_add), trained, explained_variance, return_mean}}."""
import numpy as np
MIN_ROWS = 1000
# Live setting fight_adv w (absent: 1, the column is not touched): the normalised (and clipped) advantage of every row inside a fight is multiplied by w. Fight row: rb.in_combat = combat_id >= 0, the same split as
# lam_micro / lam_macro in spire.rollout. Policy loss only: value, entropy, the confident-state mask and the advantage statistics above do not see it.
# stepper.fight_adv: {value, lam_macro: of this batch; map, fight: {policy_samples, adv_abs_before, adv_abs_after (all policy rows, host), trained, approx_kl, clip_frac, entropy, adv_abs_trained (trained rows, on the
# cards)}; cards: per card [w read back from its fight rows (null: it had none), mean |advantage| of its fight rows, of its map rows]}
FIGHT = 5  # row offset of the fight rows in stalestats' player sums


def tag(seats, fight, w): return seats + 8. * fight + w / 16.  # one training column: player count, row kind and the factor; stalestats.player_sums takes it apart on the card


def by_kind(raw_stats, sums, cards):
    out = {}
    for i, k in enumerate(("map", "fight")):
        s = sums[i * FIGHT:(i + 1) * FIGHT].sum(0); n = max(s[0], 1.); out[k] = dict(**raw_stats[k], trained=int(s[0]), approx_kl=s[1] / n, clip_frac=s[2] / n, entropy=s[3] / n, adv_abs_trained=round(s[6] / n, 5))
    c = []
    for x in cards: f, m = x[FIGHT:].sum(0), x[:FIGHT].sum(0); c.append([round(f[7] / f[0], 4) if f[0] else None, round(f[6] / max(f[0], 1.), 5), round(m[6] / max(m[0], 1.), 5)])
    return dict(out, cards=c)


def on(learner):
    h = learner.__dict__.get("hot"); return int((getattr(h, "now", None) or {}).get("adv_norm_by_players", 0))


def floor_of(learner):
    h = learner.__dict__.get("hot"); return float((getattr(h, "now", None) or {}).get("adv_norm_floor", 0.0))


def clip_of(learner):
    h = learner.__dict__.get("hot"); n = getattr(h, "now", None) or {}; return float(n.get("adv_clip", 0.0)), int(n.get("adv_clip_soft", 0))


def limit(col, c, soft=0):
    c = np.float32(c); return (c * np.tanh(col / c) if soft else np.clip(col, -c, c)).astype(col.dtype)


def clip_stats(before, after, c, pol, seats):
    """{players: (share of the policy rows above c, share of the sum of |a| taken away)}"""
    out = {}
    for k in range(1, 5):
        q = (seats == k) & pol
        if q.any(): a = np.abs(before[q]).astype(np.float64); out[k] = (float((a > c).mean()), float(1 - np.abs(after[q]).astype(np.float64).sum() / max(a.sum(), 1e-9)))
    return out


def divisor(a, common, floor):
    s = a.std(); return max(s, np.float32(floor) * common) if floor > 0 else s


def raw_stats(raw, pol, seats):
    """{players: (policy rows, mean, std)} of the raw advantages"""
    out = {}
    for k in range(1, 5):
        a = raw[(seats == k) & pol]; out[k] = (len(a), float(a.mean(dtype=np.float64)) if len(a) else 0.0, float(a.std(dtype=np.float64)) if len(a) else 0.0)
    return out


def normalise(col, raw, pol, seats, floor=0.0, used=None):
    """col (the common normalisation) with every large enough player count replaced by its own; the formula of Learner._columns"""
    out = col.copy(); common = raw[pol].std() if floor > 0 else None
    for k in range(1, 5):
        q = seats == k; a = raw[q & pol]
        if len(a) >= MIN_ROWS:
            s = divisor(a, common, floor); out[q] = (raw[q] - a.mean()) / (s + 1e-8)
            if used is not None: used[k] = float(s)
    return out


def merge(st, sums, rb):
    """the metrics table: host statistics of the batch and the sums of the captured step (stalestats.PLAYER_SUMS)"""
    out = {}
    for k, (n, mean, std) in st.items():
        q = rb.n_seats == k; c = int(q.sum())
        if not c: continue
        r, v = rb.returns[q].astype(np.float64), rb.values[q].astype(np.float64); var = float(r.var())
        d = dict(samples=c, policy_samples=n, adv_mean=round(mean, 6), adv_std=round(std, 6), return_mean=round(float(r.mean()), 5), explained_variance=round(1 - float((r - v).var()) / var, 5) if var > 0 else None)
        if sums is not None and sums[k][0] > 0: s = sums[k]; d.update(trained=int(s[0]), approx_kl=s[1] / s[0], clip_frac=s[2] / s[0], entropy=s[3] / s[0])
        if sums is not None and sums[k][5] > 0: d.update(value_loss=sums[k][4] / sums[k][5])
        out[str(k)] = d
    return out


def install(L):
    """after stalestats and actorctl"""
    C = L.Learner
    if getattr(C, "_advnorm", False): return
    import spire.trainstep as TS
    cols, upd, build = C._columns, C.update_prepared, L.build_batch

    def build_batch(segments, cfg, *a, **k): rb = build(segments, cfg, *a, **k); rb.fight_adv = float(getattr(cfg, "fight_adv", 1.)), float(cfg.lam_macro); return rb
    L.build_batch = build_batch

    def columns(self, rb, reference=None, *, plan_bonus=0.0, **k):
        pf, pi, m = cols(self, rb, reference, plan_bonus=plan_bonus, **k); seats = np.asarray(rb.n_seats)
        assert not self._beh_mix, "the player count travels in the t_add column"
        w, fight = rb.fight_adv[0], np.asarray(rb.in_combat, bool); pf[:, TS.C_TADD] = tag(seats, fight, w); raw = self._policy_advantages(rb, plan_bonus); pol = m["pol"]; f = on(self) if self.cfg.adv_norm else 0
        fl, used = floor_of(self) if f else 0.0, {}
        if f: pf[:, TS.C_ADV] = normalise(pf[:, TS.C_ADV], raw, pol, seats, fl, used)
        c, soft = clip_of(self) if self.cfg.adv_norm else (0.0, 0); cut = {}
        if c > 0:
            a = pf[:, TS.C_ADV].copy(); pf[:, TS.C_ADV] = limit(a, c, soft); cut = clip_stats(a, pf[:, TS.C_ADV], c, pol, seats)
        rb.adv_clip = (c, soft, cut); q = {"map": pol & ~fight, "fight": pol & fight}; ab = lambda x: round(float(np.abs(pf[x, TS.C_ADV]).mean(dtype=np.float64)), 5) if x.any() else 0.  # noqa: E731
        kd = {n: dict(policy_samples=int(x.sum()), adv_abs_before=ab(x)) for n, x in q.items()}
        if w != 1.: pf[fight, TS.C_ADV] *= np.float32(w)
        rb.adv_kinds = {n: dict(kd[n], adv_abs_after=ab(x)) for n, x in q.items()}
        rb.adv_players = (f, raw_stats(raw, pol, seats), fl, used)
        return pf, pi, m

    def update_prepared(self, prepared, *a, **k):
        m = upd(self, prepared, *a, **k); f, st, fl, used = prepared.rb.adv_players; z, cards = m.pop("player_sums", None), m.pop("player_cards", None)
        if isinstance(m.get("stepper"), dict) and z is not None:
            try: t = by_kind(prepared.rb.adv_kinds, z, cards)
            except Exception as x: t = dict(error=f"{type(x).__name__}: {x}"[:200])  # a measurement never ends the learner
            m["stepper"] = dict(m["stepper"], fight_adv=dict(value=prepared.rb.fight_adv[0], lam_macro=prepared.rb.fight_adv[1], **t))
        z = None if z is None else z[:FIGHT] + z[FIGHT:]
        try: t = merge(st, z, prepared.rb); [t[str(k)].update(adv_div=round(s, 6)) for k, s in used.items() if str(k) in t]; [t[str(k)].update(adv_clipped=round(x, 6), adv_cut=round(y, 6)) for k, (x, y) in prepared.rb.adv_clip[2].items() if str(k) in t]
        except Exception as x: t = dict(error=f"{type(x).__name__}: {x}"[:200])  # a measurement never ends the learner
        m["by_players"], m["adv_norm_by_players"] = t, f
        if isinstance(m.get("stepper"), dict): m["stepper"] = dict(m["stepper"], by_players=t, adv_norm_by_players=f, adv_norm_floor=fl)
        if isinstance(m.get("stepper"), dict) and prepared.rb.adv_clip[0] > 0: m["stepper"]["adv_clip"] = list(prepared.rb.adv_clip[:2])
        return m
    C._columns, C.update_prepared, C._advnorm = columns, update_prepared, True
