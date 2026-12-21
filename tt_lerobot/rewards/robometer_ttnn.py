"""Native Blackhole ``ttnn`` backend for LeRobot's ``Robometer-4B`` reward model.

Hooks directly into an unmodified ``lerobot.rewards.robometer.RobometerRewardModel`` so
``model.predict_progress(batch)``, ``make_robometer_frame_scorer(model)``, and
``score_dataset(...)`` execute the Vision Transformer + 36-layer Qwen3-VL prefill on
Tenstorrent Blackhole and apply Robometer's ``progress_head`` & ``success_head``.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from .qwen3_vl_prefill import Qwen3VLPrefillConfig, Qwen3VLPrefillEngine


class TTRobometerEngine:
    """Executes ``RobometerRewardModel._compute_rbm_logits`` on Tenstorrent Blackhole."""

    def __init__(
        self,
        model: Any,
        *,
        cfg: Qwen3VLPrefillConfig | None = None,
        mesh_device=None,
    ) -> None:
        self.robometer = model
        if cfg is None:
            cfg = Qwen3VLPrefillConfig(
                base_model_id=model.config.base_model_id,
                cache_tag="robometer_4b",
                max_seq_len=8192,
                precision="accuracy",
                dtype="bfloat8_b",
                vision_dtype="bfloat16",
            )
        self.prefill = Qwen3VLPrefillEngine(model.model, cfg, mesh_device=mesh_device)

    def close(self) -> None:
        self.prefill.close()

    @torch.no_grad()
    def compute_rbm_logits(self, inputs: dict[str, Any]) -> tuple[Tensor, Tensor]:
        """Drop-in replacement for ``RobometerRewardModel._compute_rbm_logits``."""
        prog_token_id = inputs.pop("prog_token_id", None)
        vision_start_token_id = inputs.pop("vision_start_token_id", None)
        vision_end_token_id = inputs.pop("vision_end_token_id", None)
        video_merge_size = inputs.pop("video_merge_size", 14)

        input_ids: Tensor = inputs["input_ids"]
        attention_mask: Tensor = inputs["attention_mask"]
        pixel_values: Tensor | None = inputs.get("pixel_values")
        image_grid_thw: Tensor | None = inputs.get("image_grid_thw")
        pixel_values_videos: Tensor | None = inputs.get("pixel_values_videos")
        video_grid_thw: Tensor | None = inputs.get("video_grid_thw")

        batch_size = int(input_ids.shape[0])
        img_tok_id = self.robometer.model.config.image_token_id
        vid_tok_id = self.robometer.model.config.video_token_id
        merge_sq = int(self.robometer.model.config.vision_config.spatial_merge_size) ** 2

        img_grid_cursor = 0
        img_pix_cursor = 0
        vid_grid_cursor = 0
        vid_pix_cursor = 0

        progress_list: list[Tensor] = []
        success_list: list[Tensor] = []

        for b in range(batch_size):
            mask_b = attention_mask[b].bool()
            active_ids = input_ids[b][mask_b]

            # Slice this sample's images from the flattened batch pixel_values / image_grid_thw
            pv_b = None
            grid_b = None
            if pixel_values is not None and image_grid_thw is not None:
                n_img_tokens = int((active_ids == img_tok_id).sum().item())
                acc_tokens = 0
                start_g = img_grid_cursor
                while acc_tokens < n_img_tokens and img_grid_cursor < image_grid_thw.shape[0]:
                    acc_tokens += int(image_grid_thw[img_grid_cursor].prod().item()) // merge_sq
                    img_grid_cursor += 1
                grid_b = image_grid_thw[start_g:img_grid_cursor]
                n_pix = int(grid_b.prod(dim=-1).sum().item()) if grid_b.numel() > 0 else 0
                pv_b = pixel_values[img_pix_cursor : img_pix_cursor + n_pix]
                img_pix_cursor += n_pix

            # Slice this sample's videos if in video mode
            pvv_b = None
            vgrid_b = None
            if pixel_values_videos is not None and video_grid_thw is not None:
                n_vid_tokens = int((active_ids == vid_tok_id).sum().item())
                acc_tokens = 0
                start_g = vid_grid_cursor
                while acc_tokens < n_vid_tokens and vid_grid_cursor < video_grid_thw.shape[0]:
                    acc_tokens += int(video_grid_thw[vid_grid_cursor].prod().item()) // merge_sq
                    vid_grid_cursor += 1
                vgrid_b = video_grid_thw[start_g:vid_grid_cursor]
                n_pix = int(vgrid_b.prod(dim=-1).sum().item()) if vgrid_b.numel() > 0 else 0
                pvv_b = pixel_values_videos[vid_pix_cursor : vid_pix_cursor + n_pix]
                vid_pix_cursor += n_pix

            # Run 36-layer Qwen3-VL + ViT prefill on Tenstorrent Blackhole
            hidden_b = self.prefill.prefill_hidden_states(
                active_ids,
                pixel_values=pv_b,
                image_grid_thw=grid_b,
                pixel_values_videos=pvv_b,
                video_grid_thw=vgrid_b,
            )

            # Reuse RobometerRewardModel's exact token/frame extraction & MLP heads
            head_dtype = next(self.robometer.progress_head.parameters()).dtype
            head_device = next(self.robometer.progress_head.parameters()).device
            hidden_3d = hidden_b.unsqueeze(0).to(device=head_device, dtype=head_dtype)
            ids_2d = active_ids.unsqueeze(0).to(device=head_device)

            if self.robometer.config.use_per_frame_progress_token:
                if prog_token_id is None:
                    raise KeyError("`prog_token_id` missing in batch")
                prog_b, succ_b = self.robometer._process_token_extraction(
                    hidden_3d, ids_2d, prog_token_id=int(prog_token_id)
                )
            elif self.robometer.config.use_multi_image:
                if vision_start_token_id is None or vision_end_token_id is None:
                    raise KeyError("`vision_start_token_id` / `vision_end_token_id` missing in batch")
                prog_b, succ_b = self.robometer._process_multi_image_frames(
                    hidden_3d,
                    ids_2d,
                    start_id=int(vision_start_token_id),
                    end_id=int(vision_end_token_id),
                )
            else:
                if vgrid_b is None or vision_start_token_id is None:
                    raise ValueError("video_grid_thw and vision_start_token_id required for video mode")
                prog_b, succ_b = self.robometer._process_video_frames(
                    hidden_3d,
                    ids_2d,
                    vgrid_b,
                    start_id=int(vision_start_token_id),
                    merge_size=int(video_merge_size),
                )

            progress_list.append(prog_b.squeeze(0))
            success_list.append(succ_b.squeeze(0))

        return torch.stack(progress_list, dim=0), torch.stack(success_list, dim=0)


def attach_tt_robometer(
    model: Any,
    *,
    cfg: Qwen3VLPrefillConfig | None = None,
    mesh_device=None,
) -> TTRobometerEngine:
    """Attach a Blackhole ``ttnn`` backend directly onto an unmodified ``RobometerRewardModel``."""
    engine = TTRobometerEngine(model, cfg=cfg, mesh_device=mesh_device)
    model._tt_robometer_engine = engine
    model._compute_rbm_logits = engine.compute_rbm_logits
    return engine
