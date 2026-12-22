"""Tenstorrent Blackhole inference & Zenoh lerobot-policy-server integration (Priority 2 & Track 3).

Uses lazy attribute resolution so pure-CPU tooling (e.g. ``tt-lerobot-cluster`` config parsing
or ``pytest -m "not tt"``) never imports ``ttml`` / ``ttnn`` or initializes UMD.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "PI05MegakernelBackend",
    "TTACTInferenceEngine",
    "TTPI05InferenceEngine",
    "TTPI05MegakernelAdapter",
    "TTSmolVLAInferenceEngine",
    "attach_tt_inference",
    "attach_tt_pi05_megakernel",
    "is_pi05_megakernel_available",
    "resolve_effective_engine",
    "resolve_pi05_megakernel_backend",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "TTACTInferenceEngine": ("tt_lerobot.serve.engines", "TTACTInferenceEngine"),
    "TTPI05InferenceEngine": ("tt_lerobot.serve.engines", "TTPI05InferenceEngine"),
    "TTSmolVLAInferenceEngine": ("tt_lerobot.serve.engines", "TTSmolVLAInferenceEngine"),
    "attach_tt_inference": ("tt_lerobot.serve.engines", "attach_tt_inference"),
    "PI05MegakernelBackend": ("tt_lerobot.serve.tt_pi05_adapter", "PI05MegakernelBackend"),
    "TTPI05MegakernelAdapter": ("tt_lerobot.serve.tt_pi05_adapter", "TTPI05MegakernelAdapter"),
    "attach_tt_pi05_megakernel": ("tt_lerobot.serve.tt_pi05_adapter", "attach_tt_pi05_megakernel"),
    "is_pi05_megakernel_available": ("tt_lerobot.serve.tt_pi05_adapter", "is_pi05_megakernel_available"),
    "resolve_effective_engine": ("tt_lerobot.serve.tt_pi05_adapter", "resolve_effective_engine"),
    "resolve_pi05_megakernel_backend": ("tt_lerobot.serve.tt_pi05_adapter", "resolve_pi05_megakernel_backend"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        return getattr(importlib.import_module(mod_name), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
