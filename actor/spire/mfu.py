"""model-FLOP utilisation bookkeeping (learner and actors).

FLOPs are measured, not estimated: :func:`count_flops` runs a callable under
``torch.utils.flop_counter.FlopCounterMode`` (matmuls, convolutions and attention, forward and backward) and the
callers cache the count per padded batch shape, multiplying by how often that shape ran. Peaks are dense BF16
tensor-core TFLOPS (no 2:4 sparsity)."""
from __future__ import annotations

import os
import re
import threading
from typing import Any, Callable

# (substring of torch.cuda.get_device_name, dense BF16 peak TFLOPS per GPU, approximate?)
# First match wins: more specific names first. Dense BF16 = dense FP16 tensor-core rate, at boost clock. Checked on 2026-12-31 against open tables:
#   GeForce, RTX workstation and most AMD cards: https://github.com/voidful/gpu-info-api/blob/9b0224eba9fb40e7f4cf1d0d19eeabbce8f8a33f/gpu.json
#     (from Wikipedia; GeForce: the dense FP16 tensor figure; workstation: 4 x "Half precision", its tensor column is not the dense rate; its L40
#     is the sparse rate)
#   data centre cards: https://github.com/stas00/ml-engineering/blob/261f08cbb72c8a4ee71f381583da4ec7655788ad/compute/accelerator/README.md
#   more data centre cards, lookup by name: https://github.com/karpathy/nanochat/blob/eb16d017f28f9642958e09ca9b2c42667159031f/nanochat/common.py (MIT)
#     and https://github.com/Lightning-AI/pytorch-lightning/blob/4f87061a526214cde3427686b06ea617c170e9ca/src/lightning/fabric/utilities/throughput.py (Apache-2.0)
# Still approximate: B100 (the tables disagree) and H800 SXM (in none of them). RL_PEAK_TFLOPS sets the peak of a card that is missing here.
PEAK_BF16_TFLOPS: list[tuple[str, float, bool]] = [
    # NVIDIA Blackwell
    ("GB300", 2500.0, False), ("B300", 2250.0, False), ("GB200", 2500.0, False), ("B200", 2250.0, False), ("B100", 1750.0, True),
    ("RTX PRO 6000 Blackwell", 504.0, False), ("RTX PRO 5000 Blackwell", 295.0, False), ("RTX PRO 4500 Blackwell", 220.0, False),
    ("RTX 5090", 419.0, False), ("RTX 5080", 225.1, False), ("RTX 5070 Ti", 175.8, False), ("RTX 5070", 123.5, False),
    # NVIDIA Hopper
    ("GH200", 989.0, False), ("H200 NVL", 836.0, False), ("H200", 989.0, False), ("H100 NVL", 835.0, False),
    ("H100 PCIe", 756.0, False), ("H100", 989.0, False), ("H800 PCIe", 756.0, False), ("H800", 989.0, True),
    # NVIDIA Ada
    ("L40S", 362.0, False), ("L40", 181.0, False), ("L4", 121.0, False),
    ("RTX 6000 Ada", 364.2, False), ("RTX 5880 Ada", 277.0, False), ("RTX 5000 Ada", 261.1, False), ("RTX 4500 Ada", 158.5, False),
    ("RTX 4000 Ada", 106.9, False), ("RTX 2000 Ada", 48.0, False),
    ("RTX 4090", 330.3, False), ("RTX 4080 SUPER", 208.9, False), ("RTX 4080", 194.9, False), ("RTX 4070 Ti", 160.4, False),
    ("RTX 4070", 116.6, False), ("RTX 4060", 60.5, False),
    # NVIDIA Ampere
    ("RTX A6000", 154.8, False), ("RTX A5500", 136.4, False), ("RTX A5000", 111.1, False), ("RTX A4500", 94.6, False),
    ("RTX A4000", 76.7, False), ("RTX A2000", 31.9, False),
    ("RTX A1000", 26.9, False),  # before A100
    ("A100", 312.0, False), ("A800", 312.0, False), ("A40", 149.7, False), ("A30", 165.0, False), ("A10G", 125.0, False), ("A10", 125.0, False),
    ("RTX 3090 Ti", 160.0, False), ("RTX 3090", 142.3, False), ("RTX 3080 Ti", 136.4, False), ("RTX 3080", 119.1, False),
    ("RTX 3070", 81.3, False), ("RTX 3060", 50.9, False),
    # AMD
    ("MI355X", 2500.0, False), ("MI325X", 1307.0, False), ("MI300X", 1307.0, False), ("MI300A", 980.6, False),
    ("MI250X", 383.0, False), ("MI250", 362.1, False), ("MI210", 181.0, False),
]

# bench / one-off only (never in the deployed path): count FLOPs per captured shape with FlopCounterMode, to fit the
# coefficients of an optional flops_coef.json
PROFILE = os.environ.get("RL_LP_FLOPS_PROFILE", "") not in ("", "0")
_LOCK = threading.Lock()
_COEF_P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flops_coef.json")


def _load_coef() -> dict[str, Any] | None:
    import json
    p = os.environ.get("RL_LP_FLOPS_COEF", _COEF_P)
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


# {"train": [a, b, c], "fwd": [a, b, c], "model": {...}}: FLOPs of a padded micro-batch of B samples x T tokens =
# B * (a * T + b * T^2 + c)  (a: per-token matmuls, b: attention, c: per-sample heads / loss), fitted offline
COEF = _load_coef()


def coef_ok(model_cfg: Any = None) -> bool:
    """The coefficients exist and (if they name a model shape) match this model's d_model / n_layers / d_ff."""
    if COEF is None:
        return False
    m = COEF.get("model") or {}
    if model_cfg is None:
        return True
    return all(getattr(model_cfg, k, v) == v for k, v in m.items() if k in ("d_model", "n_layers", "d_ff", "n_heads"))


def shape_flops(kind: str, batch: int, tokens: int) -> float:
    """FLOPs of one padded micro-batch (``kind`` "train" = forward + loss + backward, "fwd" = inference forward)."""
    a, b, c = COEF[kind]  # type: ignore[index]
    return batch * (a * tokens + b * tokens * tokens + c)


def peak_by_name(name: str) -> tuple[float | None, bool]:
    """(dense BF16 peak TFLOPS or None if unknown, approximate?) of a GPU name (nvidia-smi / torch spelling)."""
    own = os.environ.get("RL_PEAK_TFLOPS")
    if own:
        return float(own), False
    if "laptop" in name.lower():  # same names, lower clocks
        return None, False
    for key, peak, approx in PEAK_BF16_TFLOPS:
        if re.search(rf"(?<!\w){re.escape(key)}(?!\w)(?!\s*(Ti|SUPER|D|Max-Q|Server)\b)", name, re.I):  # not a sibling with another peak
            return peak, approx
    return None, False


def peak_tflops(device: Any = None) -> tuple[float | None, bool, str]:
    """(dense BF16 peak TFLOPS or None if unknown, approximate?, device name) of a torch device."""
    import torch
    try:
        name = torch.cuda.get_device_name(device)
    except Exception:  # noqa: BLE001
        return None, False, "?"
    return (*peak_by_name(name), name)


def count_flops(fn: Callable[[], Any]) -> float | None:
    """FLOPs of ``fn()`` (whatever autograd work it does inside, backward included), or None if counting fails.
    Serialised: FlopCounterMode's module tracker installs process-global module hooks."""
    from torch.utils.flop_counter import FlopCounterMode
    try:
        with _LOCK:
            fc = FlopCounterMode(display=False)
            with fc:
                fn()
            return float(fc.get_total_flops())
    except Exception as e:  # noqa: BLE001  (never break training for a statistic)
        print(f"[mfu] flop count failed: {type(e).__name__}: {e}", flush=True)
        return None


def mfu_fields(flops: float, flops_useful: float, seconds: float, n_gpus: int, device: Any = None) -> dict[str, Any]:
    """The learner row's MFU fields of one update (``flops`` incl. padding, over ``seconds`` of train time)."""
    peak, approx, name = peak_tflops(device)
    tf = flops / seconds / 1e12 if seconds > 0 else 0.0
    out: dict[str, Any] = {"flops_update": flops, "flops_useful": flops_useful, "train_tflops": tf,
                           "peak_tflops_per_gpu": peak, "peak_approx": approx, "mfu_gpus": n_gpus, "gpu_name": name}
    if peak:
        out["mfu"] = tf / (peak * n_gpus)
        out["mfu_useful"] = (flops_useful / seconds / 1e12 if seconds > 0 else 0.0) / (peak * n_gpus)
    return out
