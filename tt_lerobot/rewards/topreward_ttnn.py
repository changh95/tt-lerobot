"""Native Blackhole ``ttnn`` backend for LeRobot's zero-shot ``TOPReward`` model.

Computes exact ``log P("True" | video, prompt)`` via single-pass Blackhole prefill logits
at ``token_index = -2`` (bypassing vLLM's lack of ``prompt_logprobs`` on Tenstorrent).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy

from lerobot.rewards.topreward.processor_topreward import (
    TOPREWARD_FEATURE_PREFIX,
    TOPREWARD_INPUT_KEYS,
)

from .qwen3_vl_prefill import Qwen3VLPrefillConfig, Qwen3VLPrefillEngine


class TTTOPRewardEngine:
    """Executes ``TOPRewardModel.compute_log_probability`` on Tenstorrent Blackhole."""

    def __init__(
        self,
        model: Any,
        *,
        cfg: Qwen3VLPrefillConfig | None = None,
        mesh_device=None,
    ) -> None:
        self.topreward = model
        if cfg is None:
            safe_tag = model.config.vlm_name.replace("/", "_").lower()
            cfg = Qwen3VLPrefillConfig(
                base_model_id=model.config.vlm_name,
                cache_tag=f"topreward_bf16_{safe_tag}",
                max_seq_len=8192,
                precision="bf16",
                dtype="bfloat16",
                vision_dtype="bfloat16",
            )
        self.prefill = Qwen3VLPrefillEngine(model.model, cfg, mesh_device=mesh_device)

    def close(self) -> None:
        self.prefill.close()

    @torch.no_grad()
    def compute_log_probability(self, batch: Mapping[str, Any]) -> Tensor:
        """Drop-in replacement for ``TOPRewardModel.compute_log_probability``."""
        inputs: dict[str, Any] = {}
        for key in TOPREWARD_INPUT_KEYS:
            batch_key = f"{TOPREWARD_FEATURE_PREFIX}{key}"
            if batch_key not in batch:
                raise KeyError(
                    f"TOPReward batch missing `{batch_key}`. Make sure "
                    "TOPRewardEncoderProcessorStep ran before `compute_log_probability`."
                )
            inputs[key] = batch[batch_key]

        input_ids: Tensor = inputs["input_ids"]
        attention_mask: Tensor = inputs["attention_mask"]
        pixel_values_videos: Tensor = inputs["pixel_values_videos"]
        video_grid_thw: Tensor = inputs["video_grid_thw"]
        labels: Tensor = inputs["labels"]

        batch_size = int(input_ids.shape[0])
        vid_tok_id = self.topreward.model.config.video_token_id
        merge_sq = int(self.topreward.model.config.vision_config.spatial_merge_size) ** 2

        grid_cursor = 0
        pix_cursor = 0
        log_probs: list[Tensor] = []

        for b in range(batch_size):
            mask_b = attention_mask[b].bool()
            active_ids = input_ids[b][mask_b]
            target_id = labels[b, -1].reshape(1).long().cpu()

            n_vid_tokens = int((active_ids == vid_tok_id).sum().item())
            acc_tokens = 0
            start_g = grid_cursor
            while acc_tokens < n_vid_tokens and grid_cursor < video_grid_thw.shape[0]:
                acc_tokens += int(video_grid_thw[grid_cursor].prod().item()) // merge_sq
                grid_cursor += 1
            vgrid_b = video_grid_thw[start_g:grid_cursor]
            n_pix = int(vgrid_b.prod(dim=-1).sum().item()) if vgrid_b.numel() > 0 else 0
            pvv_b = pixel_values_videos[pix_cursor : pix_cursor + n_pix]
            pix_cursor += n_pix

            # Penultimate position (-2) predicts the terminal target token ("True").
            # Run full 36-layer Blackhole prefill + exact BF16 lm_head on the single
            # penultimate hidden vector to avoid BFP8 vocab-head quantization error.
            hidden_b = self.prefill.prefill_hidden_states(
                active_ids,
                pixel_values_videos=pvv_b,
                video_grid_thw=vgrid_b,
            )
            lm_head = self.topreward.model.lm_head
            logits_penult = lm_head(hidden_b[-2:-1].to(lm_head.weight.dtype)).float()
            lp = -cross_entropy(logits_penult, target_id, reduction="none")
            log_probs.append(lp.squeeze(0))

        return torch.stack(log_probs, dim=0)


def attach_tt_topreward(
    model: Any,
    *,
    cfg: Qwen3VLPrefillConfig | None = None,
    mesh_device=None,
) -> TTTOPRewardEngine:
    """Attach a Blackhole ``ttnn`` backend directly onto an unmodified ``TOPRewardModel``."""
    engine = TTTOPRewardEngine(model, cfg=cfg, mesh_device=mesh_device)
    model._tt_topreward_engine = engine
    model.compute_log_probability = engine.compute_log_probability
    return engine
