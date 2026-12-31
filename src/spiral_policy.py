"""The released 2-4 player policy: frame in, action row out. Reference implementation for one game at a time, CPU or GPU, no Triton and no compiler.

    policy = Policy("weights/cospiral-2-4p.safetensors", catalog="catalog.json", texts="texts.json")
    game = policy.new_game()                     # one per run: it remembers what was tried on the current screen
    row = game.act(team_frame, seat_frames)      # index into the ACTIONS table of team_frame

``team_frame``   bytes of the observation of the whole team (docs/INTERFACE.md)
``seat_frames``  {seat: bytes}: the same decision with every calculated column made from that seat's own hand. Needed in co-op combat whenever
                 several seats may act. Without it the policy still answers, but on inputs it was not trained with; ``missing_seat_frames`` counts it.
The training actors do the same work in batches on the GPU (actor/rldist/inferd.py, twostep.py, rowact.py)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)) if str(HERE) not in sys.path else None
os.environ.setdefault("RL_V2_ROLE", "plain")
from rldist import paths  # noqa: E402

paths.setup()
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = HERE.parent
CARD_TABLE = 1873713806  # hash of the card table the weights were trained with


# leftovers of the first network generation: random, in no file, and never read by the forward pass
UNUSED = {"multiseat_intent_missing", "type_emb.weight", "in_proj.weight", "link_own.weight", "link_rel.weight", "phi_var.1.0.weight",
          "phi_var.1.2.weight", "phi_kid.1.0.weight", "phi_kid.1.2.weight", "forecast_in.weight"}


def fingerprint(net) -> str:
    """hash of every table the network derives from the card table, the id list and the text tables"""
    import hashlib
    h = hashlib.sha256()
    for k, v in sorted(net.named_buffers()):
        if k not in UNUSED:
            v = v.detach().cpu()
            h.update(f"{k} {tuple(v.shape)} {v.dtype}".encode() + v.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


class Policy:
    def __init__(self, weights: str | Path, catalog: str | Path, texts: str | Path, config: str | Path | None = None, vocab: str | Path | None = None,
                 device: str = "cpu", check_table: bool = True, half: bool | None = None) -> None:
        """``catalog``, ``texts``: the card table and the English text tables of your own copy of the game (docs/INTERFACE.md); neither is shipped.
        ``half``: bfloat16 as in training (default on a GPU; on a CPU float32 is several times faster).
        ``check_table=False`` accepts another card table: only for interface tests."""
        if not Path(texts).is_file():  # without it some feature tables would silently stay empty
            raise FileNotFoundError(f"text tables {texts}")
        os.environ["SPIREHOST_LOCALIZATION"] = str(texts)
        import fk
        import perseat
        import rlnet
        import spire.vocab as V
        from packrows import PackCodec
        from rldist import smart2
        from spire.removal import load_rule
        from spire.schema import ResetFlag
        from spire.tokenize import Tokenizer, TokenizerConfig
        from spire.train import TrainConfig, build
        weights = Path(weights)
        c = json.loads(Path(config or weights.with_suffix(".json")).read_text())
        self.half = torch.device(device).type != "cpu" if half is None else half
        self.config, self.reset_flags, self.device = c, int(c["reset_flags"]), torch.device(device)
        assert self.reset_flags & int(ResetFlag.CALC6_TRUTH), "reset flags without the calculated tables"
        voc = V.Vocab.load(vocab or REPO / "configs/vocab.json")
        raw = json.loads(Path(catalog).read_text(encoding="utf-8"))
        self.table = V.canonical_hash(raw)
        if voc.hash != c["vocab_hash"]:
            raise ValueError(f"id list {voc.hash}, the weights need {c['vocab_hash']}")
        if check_table and self.table != c["catalog_hash"]:
            raise ValueError(f"card table {self.table}, the weights need {c['catalog_hash']} (docs/INTERFACE.md, 'Card table')")
        cat = smart2.SmartCatalogV2(raw, voc, c["card_columns"])
        cfg = build(TrainConfig, dict(run_name="policy", tokenizer=paths.localize(c["tokenizer"]), model=c["model"]))
        assert isinstance(cfg.tokenizer, TokenizerConfig)
        self.vocab, self.tok = voc, Tokenizer(voc, cfg.tokenizer)
        self.removal = load_rule(voc, cfg.tokenizer.removal_ratings) if cfg.tokenizer.removal_rule else None
        self.net = rlnet.build(cfg, self.tok, cat, c["net"]).eval().requires_grad_(False)
        if weights.suffix == ".safetensors":
            from safetensors.torch import load_file
            state = load_file(str(weights))
        else:
            state = torch.load(weights, map_location="cpu", weights_only=True)
        self.net.load_state_dict(state, strict=True)
        self.tables = fingerprint(self.net)
        if check_table and self.tables != c["feature_tables"]:
            raise ValueError(f"feature tables {self.tables}, the weights need {c['feature_tables']}: card table or text tables of another game version")
        self.net.to(self.device)
        self.codec = PackCodec(self.net.front)
        if self.codec.version != c["row_version"]:
            raise ValueError(f"feature layout {self.codec.version}, the weights need {c['row_version']}")
        self.packer = perseat.Packer(self.net, self.tok, self.codec, fk.FastExtractor(self.net, compile=False, triton_dp=False, core="eager"))
        self._stats = perseat.STATS

    @property
    def missing_seat_frames(self) -> int:
        """acting seats that had to be scored without their own calculation frame"""
        return int(self._stats["seats without a calc frame"])

    def new_game(self) -> "Game":
        return Game(self)

    @torch.no_grad()
    def scores(self, sample, seat_frames: Mapping[int, bytes] | None) -> tuple[np.ndarray, float]:
        """(one score per row of the ACTIONS table, value) of one tokenized decision"""
        from packrows import NX
        from spire.tokenize import SampleBlock
        blk = SampleBlock.from_samples([sample])
        rows = self.packer.rows(blk, [seat_frames])
        n = rows.n[0]
        up = lambda x, a: max(a, -(-int(x) // a) * a)  # noqa: E731
        sh = SimpleNamespace(batch=1, tokens=up(n[4], 64), actions=up(n[7], 16), kids=up(n[5], 64), vars=up(n[6], 64), edges=up(n[8], 64), nx=int(n[NX]))
        x = {k: v.to(self.device) for k, v in self.codec.tensors(self.codec.collate(rows, [0], sh)).items()}
        size = lambda k, m: (torch.arange(m, device=self.device) < int(n[k]))  # noqa: E731
        batch = dict(cond=torch.as_tensor(np.array(blk.cond[:1], np.int64)).to(self.device), history=torch.as_tensor(np.array(blk.history[:1], np.int16)).to(self.device),
                     tok_mask=size(4, sh.tokens)[None], act_mask=size(7, sh.actions)[None], kid_mask=size(5, sh.kids), var_mask=size(6, sh.vars),
                     ban_card_ids=torch.zeros((1, 64), dtype=torch.int16, device=self.device))
        if not self.half:
            x = {k: v.float() if v.is_floating_point() else v for k, v in x.items()}
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.half, cache_enabled=False):
            out = self.net._forward(batch, _pre=x)
        out = out[0] if isinstance(out, tuple) else out
        return out["logits"][0, :int(n[7])].float().cpu().numpy(), float(out["value"][0])


class Game:
    def __init__(self, policy: Policy) -> None:
        from spire.cycle import CycleBan
        t = policy.tok.config
        self.p, self.value, self.scores = policy, float("nan"), None
        self.guard = CycleBan(policy.vocab, commit_select=t.commit_select, removal=policy.removal, mode=t.rules_mode,
                              mask_dominated_potion_discard=t.mask_dominated_potion_discard,
                              mask_reward_relic_before_card=t.mask_reward_relic_before_card)

    def act(self, team_frame: bytes, seat_frames: Mapping[int, bytes] | None = None) -> int:
        """The greedy action. Rows that only repeat an earlier state of the same screen, and a few dominated ones, are left out as in training."""
        from spire.proto import parse_frame
        f = parse_frame(team_frame)
        s = self.p.tok.encode_batch([f]).samples()[0]
        self.guard.observe(f, s)
        self.scores, self.value = self.p.scores(s, seat_frames)
        z = self.scores.copy()
        z[list(self.guard.active_bans)] = -np.inf
        a = int(z.argmax())
        assert np.isfinite(z[a]), "no legal action"
        self.guard.record(f, a)
        return a
