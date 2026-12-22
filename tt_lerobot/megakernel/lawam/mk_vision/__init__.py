"""Qwen3-VL-2B 24L Vision + DeepStack persistent ``ttnn.generic_op`` megakernel for LaWAM."""

from .program import VisionMK

__all__ = ["VisionMK"]
