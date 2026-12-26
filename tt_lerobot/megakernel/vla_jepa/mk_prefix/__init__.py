# SPDX-License-Identifier: Apache-2.0
"""Stage 2 (PREFIX): 28L Qwen3-VL-2B LM (8-bank bfp8 persistent megakernel -> cond [32, 2048])."""

from .arena import extract_llm_layers
from .program import PrefixMK

__all__ = ["PrefixMK", "extract_llm_layers"]
