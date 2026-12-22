"""TTML (tt-train) robotics model implementations matching upstream LeRobot checkpoints 1:1."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "ACTTTML",
    "ACTTTMLConfig",
    "DiffusionTTMLConfig",
    "DiffusionUnet1dTTML",
    "MultiTaskDiTTTML",
    "MultiTaskDiTTTMLConfig",
    "PI05FlowMatchingTTML",
    "PI05TTMLConfig",
    "SmolVLAFlowMatchingTTML",
    "SmolVLATTMLConfig",
    "VQBeTTTML",
    "VQBeTTTMLConfig",
    "extract_act_inputs",
    "extract_diffusion_inputs",
    "extract_dit_inputs",
    "extract_frozen_prefix_inputs",
    "extract_pi05_inputs",
    "extract_vqbet_inputs",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ACTTTML": ("tt_lerobot.models.act_ttml", "ACTTTML"),
    "ACTTTMLConfig": ("tt_lerobot.models.act_ttml", "ACTTTMLConfig"),
    "extract_act_inputs": ("tt_lerobot.models.act_ttml", "extract_act_inputs"),
    "DiffusionTTMLConfig": ("tt_lerobot.models.diffusion_ttml", "DiffusionTTMLConfig"),
    "DiffusionUnet1dTTML": ("tt_lerobot.models.diffusion_ttml", "DiffusionUnet1dTTML"),
    "extract_diffusion_inputs": ("tt_lerobot.models.diffusion_ttml", "extract_diffusion_inputs"),
    "MultiTaskDiTTTML": ("tt_lerobot.models.dit_ttml", "MultiTaskDiTTTML"),
    "MultiTaskDiTTTMLConfig": ("tt_lerobot.models.dit_ttml", "MultiTaskDiTTTMLConfig"),
    "extract_dit_inputs": ("tt_lerobot.models.dit_ttml", "extract_dit_inputs"),
    "PI05FlowMatchingTTML": ("tt_lerobot.models.pi05_ttml", "PI05FlowMatchingTTML"),
    "PI05TTMLConfig": ("tt_lerobot.models.pi05_ttml", "PI05TTMLConfig"),
    "extract_pi05_inputs": ("tt_lerobot.models.pi05_ttml", "extract_pi05_inputs"),
    "SmolVLAFlowMatchingTTML": ("tt_lerobot.models.smolvla_ttml", "SmolVLAFlowMatchingTTML"),
    "SmolVLATTMLConfig": ("tt_lerobot.models.smolvla_ttml", "SmolVLATTMLConfig"),
    "extract_frozen_prefix_inputs": ("tt_lerobot.models.smolvla_ttml", "extract_frozen_prefix_inputs"),
    "VQBeTTTML": ("tt_lerobot.models.vqbet_ttml", "VQBeTTTML"),
    "VQBeTTTMLConfig": ("tt_lerobot.models.vqbet_ttml", "VQBeTTTMLConfig"),
    "extract_vqbet_inputs": ("tt_lerobot.models.vqbet_ttml", "extract_vqbet_inputs"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        return getattr(importlib.import_module(mod_name), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
