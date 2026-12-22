"""Qwen3-VL-2B 16-layer LM + final RMSNorm persistent ``ttnn.generic_op`` megakernel for LaWAM."""

from .program import PrefixMK

__all__ = ["PrefixMK"]
