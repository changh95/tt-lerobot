# SPDX-License-Identifier: Apache-2.0
"""Stage 2A (``GR00T_PREFIX``): 16L Qwen3-VL-2B LM persistent ``bfloat8_b`` megakernel (S_pad=512)."""

from .program import PrefixMK

__all__ = ["PrefixMK"]
