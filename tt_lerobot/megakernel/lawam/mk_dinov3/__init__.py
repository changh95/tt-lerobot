"""DINOv3 ViT-B/16 11-layer persistent ``ttnn.generic_op`` megakernel for LaWAM."""

from .program import DINOv3MK

__all__ = ["DINOv3MK"]
