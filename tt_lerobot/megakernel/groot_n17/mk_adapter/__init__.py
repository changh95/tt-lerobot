# SPDX-License-Identifier: Apache-2.0
"""Stage 2B (``GR00T_ADAPTER``): ``vlln`` + 4L VL Self-Attention + 16x Cross-Attn K/V Hoist megakernel."""

from .program import AdapterMK

__all__ = ["AdapterMK"]
