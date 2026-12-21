"""Shared Blackhole ``ttnn`` Qwen3-VL prefill engine for reward models (Robometer-4B & TOPReward).

Runs BOTH the Qwen3-VL Vision Transformer (``DropInVisionTransformer`` with DeepStack
features) and the 36-layer Qwen3-VL Language Model (``Transformer``) on a single Blackhole
chip (``P150`` / isolated ``p300c`` ASIC) in prefill-only mode, supporting:
  1. Custom fine-tuned weights (e.g. ``lerobot/Robometer-4B`` with resized vocab 151,674)
     with isolated per-checkpoint ``TT_CACHE_PATH`` so tensor caches never collide.
  2. Multi-image prompts (``pixel_values`` + ``image_grid_thw``) AND video prompts
     (``pixel_values_videos`` + ``video_grid_thw``, decomposed into per-frame temporal slices
     preserving Qwen3-VL's exact per-frame ViT attention isolation).
  3. Full prefill hidden-state extraction (``get_last_token=-1`` + final RMSNorm) for
     ``Robometer-4B``'s ``<|prog_token|>`` progress & success heads.
  4. Arbitrary-position prefill logit extraction (e.g. ``last_token_idx = seq_len - 2``)
     for zero-shot ``TOPReward`` (``log P("True" | video, prompt)``).
"""

from __future__ import annotations

import fcntl
import inspect
import math
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Tuple

import torch
import ttnn


def _ensure_tt_metal_on_path() -> Path:
    tt_metal_home = Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/experiments/tt-metal")).resolve()
    if str(tt_metal_home) not in sys.path:
        sys.path.insert(0, str(tt_metal_home))
    return tt_metal_home


def _patch_fast_pos_embed_interpolate(hf_visual) -> None:
    """Compatibility shim for ``transformers >= 5.22`` where ``fast_pos_embed_interpolate`` moved."""
    if hasattr(hf_visual, "fast_pos_embed_interpolate"):
        return
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        get_vision_interpolation_indices_and_weights,
    )

    def _fast_pos_embed_interpolate(grid_thw: torch.Tensor) -> torch.Tensor:
        interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
            grid_thw,
            num_grid_per_side=hf_visual.num_grid_per_side,
            mode=hf_visual.interpolation_mode,
            align_corners=hf_visual.interpolation_align_corners,
            spatial_merge_size=hf_visual.config.spatial_merge_size,
            kwargs={},
        )
        return (hf_visual.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)

    hf_visual.fast_pos_embed_interpolate = _fast_pos_embed_interpolate


def _build_meta_state_dict_from_hf(
    hf_model: torch.nn.Module,
    *,
    head_dim: int,
    target_vocab_size: int,
) -> dict[str, torch.Tensor]:
    """Convert any HF ``Qwen3VLForConditionalGeneration`` state_dict into tt-metal meta format."""
    from models.tt_transformers.tt.load_checkpoints import (
        convert_vision_hf_to_meta,
        standardize_hf_keys_multimodal,
    )

    sd: dict[str, torch.Tensor] = {}
    for k, v in hf_model.state_dict().items():
        t = v.detach().cpu().clone()
        if k in ("model.language_model.embed_tokens.weight", "lm_head.weight") and t.shape[0] < target_vocab_size:
            pad = torch.zeros((target_vocab_size - t.shape[0], t.shape[1]), dtype=t.dtype)
            t = torch.cat([t, pad], dim=0)
        sd[k] = t

    meta_sd = standardize_hf_keys_multimodal(sd)
    meta_sd = convert_vision_hf_to_meta(meta_sd, head_dim)
    return meta_sd


_SDPA_WINDOW_LOCAL = threading.local()
_SDPA_WINDOW_HOOKED = False


def install_vit_window_mask_wrapper(visual_model, mesh_device) -> None:
    """Mask padded zero tokens in ``tt-metal``'s ``DropInVisionTransformer`` SDPA.

    ``DropInVisionTransformer.forward_single_user`` pads each frame's patch sequence from
    ``unpadded_seq_len`` up to a multiple of 2048 with zeros and calls non-causal
    ``scaled_dot_product_attention`` without a mask, letting real patches attend to padded
    zeros (dropping ViT PCC from ~0.97 to ~0.81). Passing ``cu_window_seqlens =
    [0, unpadded_seq_len, padded_seq_len]`` isolates real patches on-device at zero extra
    memory cost.
    """
    global _SDPA_WINDOW_HOOKED
    if not _SDPA_WINDOW_HOOKED:
        orig_sdpa = ttnn.transformer.scaled_dot_product_attention

        def _windowed_sdpa(*args, **kwargs):
            cu_ws = getattr(_SDPA_WINDOW_LOCAL, "cu_window_seqlens", None)
            if cu_ws is not None and kwargs.get("is_causal") is False and kwargs.get("attn_mask") is None:
                kwargs["cu_window_seqlens"] = cu_ws
            return orig_sdpa(*args, **kwargs)

        ttnn.transformer.scaled_dot_product_attention = _windowed_sdpa
        _SDPA_WINDOW_HOOKED = True

    if getattr(visual_model, "_tt_lerobot_window_masked", False):
        return

    orig_fsu = visual_model.forward_single_user

    def _masked_forward_single_user(pixel_values: torch.Tensor, grid_thw: torch.Tensor):
        g = grid_thw.unsqueeze(0) if grid_thw.dim() == 1 else grid_thw
        unpadded = int((g[:, 1] * g[:, 2]).sum().item())
        padded = ((unpadded // 2048) + 1) * 2048
        cu = ttnn.from_torch(
            torch.tensor([0, unpadded, padded], dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
        )
        _SDPA_WINDOW_LOCAL.cu_window_seqlens = cu
        try:
            return orig_fsu(pixel_values, grid_thw)
        finally:
            _SDPA_WINDOW_LOCAL.cu_window_seqlens = None
            ttnn.deallocate(cu)

    visual_model.forward_single_user = _masked_forward_single_user
    visual_model._tt_lerobot_window_masked = True


def _build_full_bf16_precision(num_decoders: int, model_name: str):
    from models.tt_transformers.tt.model_config import (
        DecodersPrecision,
        MathFidelitySetting,
        ModelOptimizations,
        OpGroup,
        PrecisionSetting,
        TensorGroup,
    )

    conf = ModelOptimizations(
        {
            "TensorPrecision": {
                TensorGroup.WQKV: PrecisionSetting.BF16,
                TensorGroup.KV_CACHE: PrecisionSetting.BF16,
                TensorGroup.WO: PrecisionSetting.BF16,
                TensorGroup.FF1_FF3: PrecisionSetting.BF16,
                TensorGroup.FF2: PrecisionSetting.BF16,
                TensorGroup.ACTIVATION: PrecisionSetting.BF16,
            },
            "OpFidelity": {
                OpGroup.LI_QKV_DECODE: MathFidelitySetting.HIFI4,
                OpGroup.LI_QKV_PREFILL: MathFidelitySetting.HIFI4,
                OpGroup.SDPA_DECODE: MathFidelitySetting.HIFI4,
                OpGroup.SDPA_PREFILL: MathFidelitySetting.HIFI4,
                OpGroup.LI_O_DECODE: MathFidelitySetting.HIFI4,
                OpGroup.LI_O_PREFILL: MathFidelitySetting.HIFI4,
                OpGroup.LI_FF1_FF3: MathFidelitySetting.HIFI4,
                OpGroup.LI_FF2: MathFidelitySetting.HIFI4,
            },
        }
    )
    inst = DecodersPrecision(num_decoders, model_name, decoder_conf=conf)
    inst.__name__ = "bf16"
    return inst


@dataclass
class Qwen3VLPrefillConfig:
    base_model_id: str = "Qwen/Qwen3-VL-4B-Instruct"
    cache_tag: str = "qwen3_vl_4b"
    max_seq_len: int = 8192
    page_block_size: int = 32
    page_max_num_blocks: int = 1024
    use_tt_vision: bool = True
    precision: str = "accuracy"  # "bf16", "accuracy" (bf16 attn + bfp8 MLP), or "performance"
    dtype: str = "bfloat8_b"
    vision_dtype: str = "bfloat16"


class Qwen3VLPrefillEngine:
    """Single-chip Blackhole ``ttnn`` Qwen3-VL prefill engine for hidden-state & logit scoring."""

    def __init__(
        self,
        reference_model: torch.nn.Module,
        cfg: Qwen3VLPrefillConfig,
        mesh_device=None,
    ) -> None:
        _ensure_tt_metal_on_path()
        self.cfg = cfg
        self.reference_model = reference_model
        self._lock = threading.Lock()
        self._owns_device = mesh_device is None

        os.environ["HF_MODEL"] = cfg.base_model_id
        os.environ.setdefault("MESH_DEVICE", "P150")
        os.environ.setdefault("TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES", "0")
        repo_cache = Path(__file__).resolve().parents[2] / ".run" / f"tt_cache_{cfg.cache_tag}"
        repo_cache.mkdir(parents=True, exist_ok=True)
        os.environ["TT_CACHE_PATH"] = str(repo_cache)

        from models.demos.qwen3_vl.tt.common import (
            PagedAttentionConfig,
            get_hf_visual,
            get_pad_embedding,
        )
        from models.demos.qwen3_vl.tt.generator import Generator
        from models.demos.qwen3_vl.tt.model import DropInVisionTransformer, Transformer
        from models.demos.qwen3_vl.tt.model_config import VisionModelArgs
        from models.tt_transformers.tt.model_config import DecodersPrecision, ModelArgs

        if mesh_device is None:
            mesh_device = ttnn.open_mesh_device(
                ttnn.MeshShape(1, 1),
                l1_small_size=24576,
            )
        self.mesh_device = mesh_device

        tt_dtype = ttnn.bfloat16 if (cfg.dtype == "bfloat16" or cfg.precision == "bf16") else ttnn.bfloat8_b
        if cfg.precision == "bf16":
            optimizations = lambda ma: _build_full_bf16_precision(ma.n_layers, ma.model_name)
        elif cfg.precision == "accuracy":
            optimizations = lambda ma: DecodersPrecision.accuracy(ma.n_layers, ma.model_name)
        else:
            optimizations = lambda ma: DecodersPrecision.performance(ma.n_layers, ma.model_name)

        self.model_args = ModelArgs(
            mesh_device,
            instruct=True,
            max_batch_size=1,
            optimizations=optimizations,
            max_seq_len=cfg.max_seq_len,
        )
        self.model_args.use_qk_fused = False

        state_dict = _build_meta_state_dict_from_hf(
            reference_model,
            head_dim=self.model_args.head_dim,
            target_vocab_size=self.model_args.vocab_size,
        )
        self.paged_attention_config = PagedAttentionConfig(
            block_size=cfg.page_block_size,
            max_num_blocks=cfg.page_max_num_blocks,
        )
        # Serialize ONLY first-time .tensorbin cache creation across multi-chip workers;
        # once ".cache_ready" exists, all 4 chips load cached weights concurrently (LOCK_SH).
        ready_marker = repo_cache / f".cache_ready_{cfg.precision}_{cfg.dtype}_{cfg.vision_dtype}"
        lock_file = open(repo_cache / ".cache.lock", "w")
        try:
            if ready_marker.exists():
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_SH)
            else:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)

            self.model = Transformer(
                args=self.model_args,
                mesh_device=mesh_device,
                dtype=tt_dtype,
                state_dict=state_dict,
                weight_cache_path=self.model_args.weight_cache_path(tt_dtype),
                paged_attention_config=self.paged_attention_config,
            )
            self.tt_kv_cache = [layer.attention.layer_past for layer in self.model.layers]
            self.generator = Generator(
                self.model,
                self.model_args,
                mesh_device,
                processor=None,
                tokenizer=self.model_args.tokenizer,
            )

            hf_visual = get_hf_visual(reference_model)
            _patch_fast_pos_embed_interpolate(hf_visual)
            if cfg.use_tt_vision:
                vis_depth = reference_model.config.vision_config.depth
                vis_opt = (
                    _build_full_bf16_precision(vis_depth, self.model_args.CKPT_DIR)
                    if cfg.precision == "bf16"
                    else DecodersPrecision.accuracy(vis_depth, self.model_args.CKPT_DIR)
                )
                vision_args = VisionModelArgs(
                    mesh_device,
                    max_batch_size=1,
                    max_seq_len=cfg.max_seq_len,
                    optimizations=vis_opt,
                )
                vision_args.hf_config.vision_config.depth = vis_depth
                vis_tt_dtype = ttnn.bfloat16 if cfg.vision_dtype == "bfloat16" else ttnn.bfloat8_b
                self.visual_model = DropInVisionTransformer(
                    hf_visual,
                    vision_args,
                    dtype=vis_tt_dtype,
                    debug=False,
                )
                install_vit_window_mask_wrapper(self.visual_model, mesh_device)
            else:
                self.visual_model = hf_visual

            if not ready_marker.exists():
                ready_marker.touch()
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            lock_file.close()

        tok = self.model_args.tokenizer
        self.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        self.pad_embedding_tt = get_pad_embedding(reference_model, self.pad_token_id, self.model_args)
        self.page_table = torch.arange(cfg.page_max_num_blocks, dtype=torch.int32).reshape(1, -1)

    def close(self) -> None:
        if self._owns_device and self.mesh_device is not None:
            ttnn.close_mesh_device(self.mesh_device)
            self.mesh_device = None

    def _encode_visual_slices(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> Tuple[ttnn.Tensor, Optional[List[ttnn.Tensor]]]:
        """Encode 1+ images or multi-frame videos on Blackhole ViT.

        Decomposes each ``(T, H, W)`` entry into ``T`` spatial slices of ``(1, H, W)`` so both
        multi-image (Robometer) and temporal-patch video (TOPReward) inputs preserve exact
        per-frame ViT attention isolation and 2D spatial RoPE.
        """
        if not self.cfg.use_tt_vision:
            with torch.no_grad():
                out = self.visual_model(
                    pixel_values.to(next(self.reference_model.parameters()).dtype),
                    grid_thw=grid_thw,
                )
                if hasattr(out, "pooler_output"):
                    img_emb, ds = out.pooler_output, getattr(out, "deepstack_features", None)
                elif isinstance(out, tuple):
                    img_emb, ds = out
                else:
                    img_emb, ds = out, None
            img_tt = ttnn.from_torch(
                img_emb.to(torch.bfloat16),
                device=self.mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
            )
            ds_tt = (
                [
                    ttnn.from_torch(
                        d.to(torch.bfloat16),
                        device=self.mesh_device,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                    )
                    for d in ds
                ]
                if ds is not None
                else None
            )
            return img_tt, ds_tt

        img_parts: List[ttnn.Tensor] = []
        ds_parts: Optional[List[List[ttnn.Tensor]]] = None
        offset = 0
        for idx in range(grid_thw.shape[0]):
            t_dim, h_dim, w_dim = (int(x) for x in grid_thw[idx].tolist())
            patches_per_frame = h_dim * w_dim
            frame_grid = torch.tensor([[1, h_dim, w_dim]], dtype=grid_thw.dtype)
            for _ in range(t_dim):
                pv = pixel_values[offset : offset + patches_per_frame]
                offset += patches_per_frame
                emb, ds = self.visual_model.forward_single_user(pv, grid_thw=frame_grid)
                img_parts.append(emb)
                if ds is not None:
                    if ds_parts is None:
                        ds_parts = [[] for _ in range(len(ds))]
                    for j, d in enumerate(ds):
                        ds_parts[j].append(d)

        if len(img_parts) == 1:
            return img_parts[0], ([parts[0] for parts in ds_parts] if ds_parts is not None else None)

        merged_img = ttnn.concat(img_parts, dim=0)
        for p in img_parts:
            ttnn.deallocate(p)
        merged_ds = None
        if ds_parts is not None:
            merged_ds = [ttnn.concat(parts, dim=0) for parts in ds_parts]
            for parts in ds_parts:
                for p in parts:
                    ttnn.deallocate(p)
        return merged_img, merged_ds

    def _compute_multimodal_rope(
        self,
        input_ids: torch.Tensor,
        *,
        image_grid_thw: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        from models.tt_transformers.tt.load_checkpoints import convert_rope_style_hf_to_meta

        ids_2d = input_ids.unsqueeze(0) if input_ids.dim() == 1 else input_ids
        seq_len = int(ids_2d.shape[-1])
        padded_len = min(self.model_args.max_seq_len, max(2 ** math.ceil(math.log(max(seq_len, 2), 2)), 128))
        padded_ids = torch.nn.functional.pad(ids_2d, (0, padded_len - seq_len), value=self.pad_token_id)
        padded_mask = torch.ones_like(padded_ids, dtype=torch.int64)

        rope_kwargs = dict(
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=padded_mask,
        )
        if "mm_token_type_ids" in inspect.signature(self.reference_model.model.get_rope_index).parameters:
            cfg = self.reference_model.config
            mm_types = torch.zeros_like(padded_ids, dtype=torch.int32)
            if getattr(cfg, "image_token_id", None) is not None:
                mm_types[padded_ids == cfg.image_token_id] = 1
            if getattr(cfg, "video_token_id", None) is not None:
                mm_types[padded_ids == cfg.video_token_id] = 2
            rope_kwargs["mm_token_type_ids"] = mm_types

        position_ids, _ = self.reference_model.model.get_rope_index(padded_ids, **rope_kwargs)
        x = SimpleNamespace(device=torch.device("cpu"), dtype=torch.bfloat16)
        cos, sin = self.reference_model.model.language_model.rotary_emb(x, position_ids)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        cos, sin = convert_rope_style_hf_to_meta(cos, sin)
        return cos, sin

    def _prepare_single_sample_inputs(
        self,
        input_ids: torch.Tensor,
        *,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
    ) -> Tuple[ttnn.Tensor, Optional[List[ttnn.Tensor]], torch.Tensor, torch.Tensor, int]:
        """Build padded Blackhole prefill embeddings, deepstack features, and mRoPE cos/sin."""
        from models.demos.qwen3_vl.tt.common import preprocess_inputs_prefill_single_user_ttnn

        ids_1d = input_ids.reshape(-1).cpu()
        actual_len = int(ids_1d.shape[0])
        active_mask = torch.ones(actual_len, dtype=torch.long)

        # 1. Text embeddings on CPU -> Blackhole
        with torch.no_grad():
            text_embeds = self.reference_model.model.language_model.embed_tokens(ids_1d.unsqueeze(0)).squeeze(0)
        input_embeds_tt = ttnn.from_torch(
            text_embeds.to(torch.bfloat16),
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                self.mesh_device, dims=(None, 1), mesh_shape=self.model_args.cluster_shape
            ),
        )

        # 2. Vision embeddings (image or video) + scatter into placeholder token indices
        deepstack_tt: Optional[List[ttnn.Tensor]] = None
        if pixel_values is not None and image_grid_thw is not None and image_grid_thw.numel() > 0:
            vis_embeds, vis_ds = self._encode_visual_slices(pixel_values.cpu(), image_grid_thw.cpu())
            vis_tok_id = self.reference_model.config.image_token_id
        elif pixel_values_videos is not None and video_grid_thw is not None and video_grid_thw.numel() > 0:
            vis_embeds, vis_ds = self._encode_visual_slices(pixel_values_videos.cpu(), video_grid_thw.cpu())
            vis_tok_id = self.reference_model.config.video_token_id
        else:
            vis_embeds, vis_ds, vis_tok_id = None, None, None

        if vis_embeds is not None and vis_tok_id is not None:
            mask_indices = torch.where(ids_1d == vis_tok_id)[0]
            if int(mask_indices.numel()) != int(vis_embeds.shape[0]):
                raise ValueError(
                    f"Vision token mismatch: {int(mask_indices.numel())} placeholders vs "
                    f"{int(vis_embeds.shape[0])} visual features"
                )
            idx_2d = mask_indices.view(-1, 1).expand(vis_embeds.shape[0], vis_embeds.shape[1])
            idx_tt = ttnn.from_torch(
                idx_2d,
                device=self.mesh_device,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            zeros_tt = ttnn.zeros_like(input_embeds_tt)
            merged = ttnn.scatter(input_embeds_tt, 0, idx_tt, vis_embeds)
            ttnn.deallocate(input_embeds_tt)
            input_embeds_tt = merged
            if vis_ds is not None:
                deepstack_tt = []
                for d in vis_ds:
                    deepstack_tt.append(ttnn.scatter(zeros_tt, 0, idx_tt, d))
                    ttnn.deallocate(d)
            ttnn.deallocate(zeros_tt)
            ttnn.deallocate(idx_tt)
            ttnn.deallocate(vis_embeds)

        input_prefill, deepstack_processed, decoding_pos, _ = preprocess_inputs_prefill_single_user_ttnn(
            input_embeds_tt,
            self.model_args,
            active_mask,
            pad_embedding=self.pad_embedding_tt,
            deepstack_visual_embeds=deepstack_tt,
        )
        ttnn.deallocate(input_embeds_tt)
        if deepstack_tt is not None:
            for d in deepstack_tt:
                ttnn.deallocate(d)

        cos, sin = self._compute_multimodal_rope(
            ids_1d,
            image_grid_thw=image_grid_thw.cpu() if image_grid_thw is not None else None,
            video_grid_thw=video_grid_thw.cpu() if video_grid_thw is not None else None,
        )
        return input_prefill, deepstack_processed, cos, sin, int(decoding_pos)

    @torch.no_grad()
    def prefill_hidden_states(
        self,
        input_ids: torch.Tensor,
        *,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run full 36-layer Blackhole prefill and return normalized hidden states ``[seq_len, H]``."""
        from models.demos.qwen3_vl.tt.common import (
            get_block_size,
            get_max_prefill_chunk_size,
            num_blocks_in_seq,
        )

        with self._lock:
            input_prefill, deepstack_processed, cos, sin, actual_len = self._prepare_single_sample_inputs(
                input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
            )
            tokens_3d = ttnn.unsqueeze(input_prefill, 0)
            seq_len = int(tokens_3d.shape[1])
            page_table_user = self.generator._ttt_generator._get_prefill_user_page_table(
                self.page_table, self.tt_kv_cache, actual_len
            )

            try:
                if seq_len <= self.model_args.max_prefill_chunk_size:
                    (
                        prefill_input,
                        rot_mats_prefill,
                        page_table_tt,
                        _,
                        ds_in,
                    ) = self.model.prepare_inputs_prefill(
                        tokens_3d,
                        rot_mats=(cos, sin),
                        page_table=page_table_user,
                        deepstack_visual_embeds=deepstack_processed,
                    )
                    tt_hidden = self.model.ttnn_prefill_forward(
                        prefill_input,
                        rot_mats_global=[rm[0:1, ...] for rm in rot_mats_prefill],
                        user_id=0,
                        page_table=page_table_tt,
                        get_last_token=-1,
                        kv_cache=self.tt_kv_cache,
                        deepstack_visual_embeds=ds_in,
                    )
                    hidden_torch = ttnn.to_torch(
                        tt_hidden,
                        mesh_composer=ttnn.ConcatMeshToTensor(self.mesh_device, dim=-1),
                    )
                    ttnn.deallocate(tt_hidden)
                    ttnn.deallocate(prefill_input)
                    if page_table_tt is not None:
                        ttnn.deallocate(page_table_tt)
                    raw_hidden = hidden_torch[0, 0, :actual_len, :].contiguous()
                else:
                    # Chunked prefill returning concatenated hidden states across all chunks
                    chunk_size = get_max_prefill_chunk_size(seq_len, self.model_args.max_prefill_chunk_size)
                    block_size = get_block_size(self.tt_kv_cache)
                    num_pad_blocks = num_blocks_in_seq(seq_len, block_size) - page_table_user.shape[1]
                    pt_padded = (
                        torch.cat([page_table_user, torch.zeros(1, num_pad_blocks, dtype=torch.int32)], dim=-1)
                        if num_pad_blocks > 0
                        else page_table_user
                    )
                    chunks_out: List[torch.Tensor] = []
                    for chunk_start in range(0, seq_len, chunk_size):
                        if chunk_start >= actual_len:
                            break
                        chunk_end = chunk_start + chunk_size
                        chunk_tokens = tokens_3d[:, chunk_start:chunk_end]
                        ds_chunk = (
                            [d[chunk_start:chunk_end] for d in deepstack_processed]
                            if deepstack_processed is not None
                            else None
                        )
                        chunk_pt = page_table_user[:, chunk_start // block_size : chunk_end // block_size]
                        (
                            chunk_in,
                            chunk_rot,
                            pt_tt,
                            chunk_pt_tt,
                            ds_chunk,
                        ) = self.model.prepare_inputs_prefill(
                            chunk_tokens,
                            rot_mats=(cos, sin),
                            start_pos=chunk_start,
                            page_table=pt_padded,
                            chunk_page_table=chunk_pt,
                            deepstack_visual_embeds=ds_chunk,
                        )
                        tt_h = self.model.ttnn_prefill_forward(
                            chunk_in,
                            rot_mats_global=[rm[0:1, ...] for rm in chunk_rot],
                            user_id=0,
                            page_table=pt_tt,
                            chunk_page_table=chunk_pt_tt,
                            chunk_start_idx=chunk_start,
                            get_last_token=-1,
                            kv_cache=self.tt_kv_cache,
                            deepstack_visual_embeds=ds_chunk,
                        )
                        h_pt = ttnn.to_torch(
                            tt_h,
                            mesh_composer=ttnn.ConcatMeshToTensor(self.mesh_device, dim=-1),
                        )
                        ttnn.deallocate(tt_h)
                        ttnn.deallocate(chunk_in)
                        if pt_tt is not None:
                            ttnn.deallocate(pt_tt)
                        if chunk_pt_tt is not None:
                            ttnn.deallocate(chunk_pt_tt)
                        chunks_out.append(h_pt[0, 0, :, :].contiguous())
                    raw_hidden = torch.cat(chunks_out, dim=0)[:actual_len, :].contiguous()
            finally:
                ttnn.deallocate(input_prefill)
                if deepstack_processed is not None:
                    for d in deepstack_processed:
                        ttnn.deallocate(d)

        # Apply exact final RMSNorm from the reference model
        norm_mod = self.reference_model.model.language_model.norm
        norm_dtype = norm_mod.weight.dtype
        return norm_mod(raw_hidden.to(norm_dtype))

    @torch.no_grad()
    def prefill_logits_at_position(
        self,
        input_ids: torch.Tensor,
        *,
        token_index: int,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run Blackhole prefill and return vocab logits ``[vocab_size]`` at ``token_index``."""
        with self._lock:
            input_prefill, deepstack_processed, cos, sin, actual_len = self._prepare_single_sample_inputs(
                input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
            )
            idx = token_index if token_index >= 0 else (actual_len + token_index)
            if not (0 <= idx < actual_len):
                raise IndexError(f"token_index={token_index} out of bounds for actual_len={actual_len}")
            page_table_user = self.generator._ttt_generator._get_prefill_user_page_table(
                self.page_table, self.tt_kv_cache, actual_len
            )
            try:
                logits = self.generator.prefill_forward_single_user_text(
                    ttnn.unsqueeze(input_prefill, 0),
                    page_table=page_table_user,
                    user_id=0,
                    last_token_idx=idx,
                    rot_mats=(cos, sin),
                    kv_cache=self.tt_kv_cache,
                    deepstack_visual_embeds=deepstack_processed,
                )
            finally:
                ttnn.deallocate(input_prefill)
                if deepstack_processed is not None:
                    for d in deepstack_processed:
                        ttnn.deallocate(d)
        return logits.reshape(-1).float()
