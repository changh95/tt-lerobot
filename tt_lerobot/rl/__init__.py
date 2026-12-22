"""Blackhole TTML RL Post-Training (GRPO) for LeRobot Action-Chunking & VLA Policies (Track 3C)."""

from .grpo_vla import (
    GRPOBatch,
    VLAGRPOConfig,
    compute_group_advantages,
    grpo_action_chunk_loss_ttml,
    run_act_pusht_grpo_posttraining,
)

__all__ = [
    "GRPOBatch",
    "VLAGRPOConfig",
    "compute_group_advantages",
    "grpo_action_chunk_loss_ttml",
    "run_act_pusht_grpo_posttraining",
]
