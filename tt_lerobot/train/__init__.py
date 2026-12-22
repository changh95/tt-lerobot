"""LeRobot training loops powered by tt-train (ttml) on Tenstorrent Blackhole.

Uses lazy attribute resolution so pure-CPU imports of ``tt_lerobot.train.train_utils``
never import ``ttml`` / ``ttnn`` or initialize UMD.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "ACTTrainConfig",
    "DiffusionTrainConfig",
    "PI05TrainConfig",
    "SmolVLATrainConfig",
    "train_act_ttml",
    "train_diffusion_ttml",
    "train_pi05_ttml",
    "train_smolvla_ttml",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ACTTrainConfig": ("tt_lerobot.train.act_trainer", "ACTTrainConfig"),
    "train_act_ttml": ("tt_lerobot.train.act_trainer", "train_act_ttml"),
    "DiffusionTrainConfig": ("tt_lerobot.train.diffusion_trainer", "DiffusionTrainConfig"),
    "train_diffusion_ttml": ("tt_lerobot.train.diffusion_trainer", "train_diffusion_ttml"),
    "PI05TrainConfig": ("tt_lerobot.train.pi05_trainer", "PI05TrainConfig"),
    "train_pi05_ttml": ("tt_lerobot.train.pi05_trainer", "train_pi05_ttml"),
    "SmolVLATrainConfig": ("tt_lerobot.train.smolvla_trainer", "SmolVLATrainConfig"),
    "train_smolvla_ttml": ("tt_lerobot.train.smolvla_trainer", "train_smolvla_ttml"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        return getattr(importlib.import_module(mod_name), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
