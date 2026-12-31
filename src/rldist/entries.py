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
    patches.apply(opts)
    import spire.train as T
    T._process_entry(T.actor_main, *args)
