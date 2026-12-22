"""VLMToLAMQFormer + 12-layer AdaLN LAMDecoderV2 persistent ``ttnn.generic_op`` megakernel for LaWAM."""

from .program import LAMDecoderMK

__all__ = ["LAMDecoderMK"]
