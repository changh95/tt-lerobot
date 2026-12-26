# SPDX-License-Identifier: Apache-2.0
"""Stage 1 (VISION): 24L Qwen3-VL-2B ViT + DeepStack mergers (8-bank bfp8 persistent megakernel)."""

from .arena import fold_vision
from .program import VisionMK

__all__ = ["VisionMK", "fold_vision"]
