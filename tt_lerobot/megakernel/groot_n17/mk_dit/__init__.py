# SPDX-License-Identifier: Apache-2.0
"""Stage 3 (``GR00T_DIT``): StateEnc + 32L AlternateVLDiT x N=1..16 + ActionEnc/Dec/Euler megakernel."""

from .program import DiTMK

__all__ = ["DiTMK"]
