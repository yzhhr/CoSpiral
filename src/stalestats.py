"""PPO statistics by age of the data (updates between acting and training), summed inside the captured step: no extra upload and no recompile.
The age bucket travels in the training column logp_ref, which only decoupled_clip_anchor reads (off in the main run; asserted).
metrics["stale_buckets"] = [{age, samples, kl, clipfrac, ratio_dev, ess, grad_share}, ...]; grad_share = the bucket's part of sum |d surrogate / d logp| = |advantage| * ratio where the clip lets the gradient through."""
import inspect, os
import numpy as np, torch
EDGES = tuple(int(x) for x in os.environ.get("RL_STALE_EDGES", "2,5,9,13,19,27,40,60").split(","))  # updates; bucket b holds EDGES[b-1] <= age < EDGES[b]
NB, NS = len(EDGES) + 1, 6


def row_sums(sums, pf_ref, log_ratio, ratio, adv, pmf, clip):
    b = pf_ref.long().clamp(0, NB - 1); act = torch.where(adv >= 0, ratio <= 1 + clip, ratio >= 1 - clip).float()
    x = torch.stack([pmf, ((ratio - 1) - log_ratio) * pmf, ((ratio - 1).abs() > clip).float() * pmf, ratio * pmf, ratio.square() * pmf, adv.abs() * ratio * act * pmf], 1)
    sums.index_add_(0, b, x.float())


PLAYER_SUMS = ("policy rows", "kl", "clipped", "entropy", "value loss", "value rows", "|advantage|", "fight factor")


def player_sums(sums, tag, log_ratio, ratio, pmf, clip, ent, ce, vw, adv):
    """the same by player count (advnorm.py; row 0 is padding), map rows first, then + 5 the rows inside a fight. tag: advnorm.tag"""
    whole = tag.floor(); fight = (whole >= 8).long(); seats = (whole - 8 * fight).long().clamp(0, 4) + 5 * fight; w = (tag - whole) * 16
    x = torch.stack([pmf, ((ratio - 1) - log_ratio) * pmf, ((ratio - 1).abs() > clip).float() * pmf, ent * pmf, ce * vw, vw, adv.abs() * pmf, w * pmf], 1); sums.index_add_(0, seats, x.float())


def table(s):
    s = np.asarray(s, np.float64); g = max(s[:, 5].sum(), 1e-30); lab = [f"{a}-{b - 1}" for a, b in zip((0, *EDGES), EDGES)] + [f"{EDGES[-1]}+"]
    return [dict(age=l, samples=int(r[0]), kl=r[1] / r[0], clipfrac=r[2] / r[0], ratio_mean=r[3] / r[0], ess=r[3] ** 2 / max(r[4], 1e-30) / r[0], grad_share=r[5] / g) for l, r in zip(lab, s) if r[0] > 0]


def install(L):
    import spire.trainstep as TS, spire.replica as RP
    A, M = L._Accum, TS.MicroStepper
    if getattr(A, "_stale", False): return
    src = inspect.getsource(M._body); assert "            ce = -(p_tgt * F.log_softmax(out[\"value_logits\"], dim=-1)).sum(-1)\n" in src, "spire.trainstep changed"; a = "        with torch.no_grad():\n            kl = ((ratio_ref - 1) - log_ratio_ref) * pmf\n"; assert src.count(a) == 1, "spire.trainstep changed"
    e = "eps = None if self._exploration is None else self._exploration[pi[:, 1]]"; assert src.count(e) == 1, "spire.trainstep changed"
    src = src.replace(e, "eps = None if self._exploration is None else pf[:, C_TKEEP]")  # the exploration the row was sampled with (actorctl._columns)
    src = src.replace(a, a.replace("            kl =", "            if not self.distil: _stale_rows(acc.stale, pf[:, C_REF], log_ratio, ratio, adv, pmf, cfg.clip); _player_rows(acc.players, pf[:, C_TADD], log_ratio, ratio, pmf, cfg.clip, ent, ce, vw, adv)\n            kl =")); ns = {}
    TS._stale_rows, TS._player_rows = row_sums, player_sums; exec(compile("if 1:\n" + src, TS.__file__ + ":_body+stale", "exec"), TS.__dict__, ns); M._body = ns["_body"]
    init, tens, res, cols, sums = A.__init__, A.tensors, A.result, L.Learner._columns, RP.stepper_sums

    def init2(self, device): init(self, device); self.stale = torch.zeros(NB, NS, device=device); self.players = torch.zeros(10, len(PLAYER_SUMS), device=device); self.cards = None

    def result(self): r = res(self); r["stale_buckets"] = table(self.stale.detach().cpu().numpy()); r["player_sums"] = self.players.detach().cpu().double().numpy(); c = self.cards or [self.players]; r["player_cards"] = [x.detach().cpu().double().numpy() for x in c]; self.cards = None; return r

    def columns(self, rb, reference=None, **k):
        assert reference is None and not self.cfg.decoupled_clip_anchor, "stalestats uses the logp_ref column"
        pf, pi, m = cols(self, rb, reference, **k); pf[:, TS.C_REF] = np.digitize(rb.staleness, EDGES)
        if self._exploration is not None:
            assert not self._beh_mix, "the exploration travels in the t_keep column"
            pf[:, TS.C_TKEEP] = self._exploration.cpu().numpy()[np.asarray(rb.kinds, np.int64)]  # the run's own table; actorctl puts the live one over it
        return pf, pi, m
    A.__init__, A.tensors, A.result, A._stale, L.Learner._columns = init2, lambda self: [*tens(self), self.stale, self.players], result, True, columns  # tensors(): reset, snapshot, restore cover it; the last one, so result()'s names still match
    f = lambda acc: [*sums(acc), acc.stale, acc.players]  # noqa: E731
    RP.stepper_sums = f; merge = RP.Replica.merge_into

    def merge2(self, acc, *a, **k): acc.cards = [acc.players.detach().clone()] + [w.acc.players.detach().clone() for w in self.workers]; return merge(self, acc, *a, **k)  # every card's own sums, before they are added up on card 0
    RP.Replica.merge_into = merge2
