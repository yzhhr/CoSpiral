"""Spawn targets: apply the run's patches in the child, then run spire's own learner / actor main."""
from __future__ import annotations

import signal
from typing import Any

from . import paths

paths.setup()


def learner_entry(opts: dict[str, Any], *args: Any) -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)  # the supervisor stops it (final checkpoint) on SIGTERM
    import os
    os.environ.setdefault("RL_MEGA_ROLE", "learner")  # rldist/ccache.py file name
    from . import patches
    patches.apply(opts)
    import spire.train as T
    T._process_entry(T.learner_main, *args)


def actor_entry(opts: dict[str, Any], *args: Any) -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)  # the agent stops it via the stop event
    import os
    os.environ.setdefault("RL_MEGA_ROLE", "actor")  # rldist/ccache.py file name
    from . import patches
    fc = opts.pop("_fc", None)
    patches.apply(opts)
    import spire.train as T
    if os.environ.get("RL_INFER_DIR"):  # one inference server per GPU (rldist.inferd): no CUDA in this process
        from . import inferd
        cfg_d, slot, inc = args[0], args[1], args[2]
        d, n = os.environ["RL_INFER_DIR"].split("|"), int(cfg_d["actor"]["actors"])
        os.environ["RL_INFER_CID"] = str(slot % 256 if n else 0)
        os.environ["RL_INFER_DIR"] = d[(slot % 256) % len(d)]
        cfg_d["actor"].update(device="cpu", devices=["cpu"], use_graphs=False)
        inferd.install_client()
        if inferd.rowexp.ROWS:
            inferd.rowexp.install_client(opts.get("v2"))
        if inferd.twostep.ON:  # after patches.apply, which switches the per-seat calc frames off
            inferd.rowexp.path()
            import seatrows
            seatrows.install_host()
    if opts.get("v2"):  # main run: every segment carries the progress part of its rewards
        from . import rowexp
        rowexp.path()
        import shaping
        import spire.rollout as RO
        shaping.install_actor(RO)
        import fcagent
        import rewardw
        rewardw.install_actor(RO)
        fcagent.install_store(RO, fc, args[1] % 256)
    if (opts.get("v2") or {}).get("team_deck"):  # balanced line-up shuffle per actor process (spire.train.actor_main)
        os.environ["RL_TEAM_DECK"] = "1"
    T._process_entry(T.actor_main, *args)
