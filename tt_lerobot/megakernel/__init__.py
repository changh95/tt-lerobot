"""Modular persistent ``ttnn.generic_op`` megakernel framework for Blackhole VLAs & World Action Models."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "CompiledPreset",
    "MEGAKERNEL_CATALOG",
    "MegakernelCatalogEntry",
    "PersistentBufferRegistry",
    "RuntimeRequest",
    "open_megakernel_device",
]

_LAZY: dict[str, tuple[str, str]] = {
    "CompiledPreset": ("tt_lerobot.megakernel.common", "CompiledPreset"),
    "MEGAKERNEL_CATALOG": ("tt_lerobot.megakernel.registry", "MEGAKERNEL_CATALOG"),
    "MegakernelCatalogEntry": ("tt_lerobot.megakernel.registry", "MegakernelCatalogEntry"),
    "PersistentBufferRegistry": ("tt_lerobot.megakernel.common", "PersistentBufferRegistry"),
    "RuntimeRequest": ("tt_lerobot.megakernel.common", "RuntimeRequest"),
    "open_megakernel_device": ("tt_lerobot.megakernel.common", "open_megakernel_device"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        mod, attr = _LAZY[name]
        return getattr(importlib.import_module(mod), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
