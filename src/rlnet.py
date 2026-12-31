"""Networks of archs.py specs (front end v2, wide / SwiGLU trunks) inside the RL code: patches spire.train.build_net.
spec = {"model": {ModelConfig overrides}, "ext": archs extension}; stored in every student checkpoint (meta["spec"])."""
import dataclasses, json, os, torch


def spec_of(name):
    import archs
    if name == "mid":
        return {"model": dict(archs.MID_FRONT, n_layers=6), "ext": None}
    o, e = archs.NEW[name]
    return {"model": dict(o), "ext": e}


def build(cfg, tok, catalog, spec):
    import archs
    from spire.model import SpireNet
    return archs.apply(SpireNet(tok.layout, dataclasses.replace(cfg.model.config(), **spec["model"]), catalog), spec["ext"], tok.layout)


def install(spec):
    import spire.train as T
    T.build_net = lambda cfg, tok, catalog: build(cfg, tok, catalog, spec)


def config(run):
    """(cfg, tok, catalog, vocab) of a run dir (rl_config.json + rl.json; call rldist.patches.apply first)"""
    from rldist import paths
    import spire.train as T
    from spire.tokenize import Tokenizer
    f = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"rlnet-{os.getpid()}.json")
    with open(f, "w") as h:
        json.dump(paths.localize(json.load(open(os.path.join(run, "rl_config.json")))), h)
    cfg = T.load_config(f); os.unlink(f)
    v, cat = T.load_vocab(cfg)
    return cfg, Tokenizer(v, cfg.tokenizer), cat, v




def _plain(v): return list(v) if isinstance(v, (tuple, list)) else getattr(v, "value", v)


def teacher(path, cfg, tok, cat):
    """frozen teacher on the run's own tokenizer: a checkpoint of the previous run (run architecture) or a SpireNet v2.2 release file (its own size and
    plain catalog; EMA weights = the acting weights in both)"""
    from spire.model import SpireNet
    ck = torch.load(path, map_location="cpu", weights_only=False); up = ck.get("counters", {})
    net = SpireNet(tok.layout, cfg.model.config(), cat); w = ck["ema"] if "ema" in ck else ck["state"]; own = net.state_dict()
    if own.keys() == w.keys() and all(own[k].shape == w[k].shape for k in own):  # by the weights: newer checkpoints carry extra.model_config too
        net.load_state_dict(w)
        return net.eval().requires_grad_(False), up.get("updates")
    assert "model_config" in ck.get("extra", {}), f"{path}: neither the run's network nor a v2.2 release file"
    from spire.model import ModelConfig
    from spire.vocab import Catalog
    x, sd = ck["extra"], ck["ema"]; names = {f.name for f in dataclasses.fields(tok.config)}
    diff = {k: (v, getattr(tok.config, k)) for k, v in x["tokenizer"].items() if k in names and k != "removal_ratings" and _plain(v) != _plain(getattr(tok.config, k))}
    assert not diff and int(x["actor_reset_flags"]) == int(cfg.actor.reset_flags), f"{path}: made for other samples {diff}, flags {x['actor_reset_flags']}"
    mc = ModelConfig(**{f.name: x["model_config"][f.name] for f in dataclasses.fields(ModelConfig) if f.name in x["model_config"]})
    b = cfg.model.config(); assert (mc.value_bins, mc.value_vmin, mc.value_vmax) == (b.value_bins, b.value_vmin, b.value_vmax), "another value support"
    kw = dict(relic_mech_v2=int(sd["relic_mech.global_in.weight"].shape[1]) > 29) if "relic_mech.global_in.weight" in sd else {}
    if mc.fool_control_v1: kw["fool_control_v2"] = "fool_control_v1.hand_v2_out.weight" in sd
    net = SpireNet(tok.layout, mc, Catalog(cat.raw, tok.vocab), **kw); net.load_state_dict(sd, strict=True)
    return net.eval().requires_grad_(False), up.get("version")
