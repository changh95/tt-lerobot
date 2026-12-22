"""Native Tenstorrent Blackhole Qwen3-VL-4B engine wrapping tt-metal's ``models/demos/qwen3_vl``.

Runs BOTH the Vision Transformer (``DropInVisionTransformer``, including DeepStack visual
embeddings) and the 28-layer Qwen3-VL Language Model (``Transformer`` + paged-attention
decode) on a single Blackhole chip (``P150`` / isolated ``p300c`` ASIC).

Powers:
  - Priority 3: OpenAI-compatible ``/v1/chat/completions`` server (``tt-lerobot-vlm-server``)
    for unmodified ``lerobot-annotate`` and ``lerobot.rollout.planner.VlmPlanner`` (System 2)
    running concurrently alongside System 1 ``tt-lerobot-policy-server`` on another chip.
  - Priority 4: Prefill-only ``Robometer-4B`` & zero-shot ``TOPReward`` (``lerobot-score``).
"""

from __future__ import annotations

import base64
import io
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image
import ttnn


def _ensure_tt_metal_on_path() -> Path:
    tt_metal_home = Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/experiments/tt-metal")).resolve()
    if str(tt_metal_home) not in sys.path:
        sys.path.insert(0, str(tt_metal_home))
    return tt_metal_home


def _decode_image_from_url(url: str) -> Image.Image:
    if url.startswith("data:"):
        _, b64 = url.split(",", 1)
        raw = base64.b64decode(b64)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if url.startswith("file://"):
        return Image.open(url[7:]).convert("RGB")
    if Path(url).is_file():
        return Image.open(url).convert("RGB")
    import requests

    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return Image.open(io.BytesIO(resp.content)).convert("RGB")


def convert_openai_messages_to_qwen(
    messages: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Image.Image]]:
    """Convert OpenAI ``chat.completions`` messages into Qwen3-VL processor format + PIL image list."""
    qwen_msgs: List[Dict[str, Any]] = []
    pil_images: List[Image.Image] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, str):
            qwen_msgs.append({"role": role, "content": [{"type": "text", "text": content}]})
            continue
        new_parts: List[Dict[str, Any]] = []
        for part in content:
            ptype = part.get("type")
            if ptype == "text":
                new_parts.append({"type": "text", "text": part.get("text", "")})
            elif ptype == "image_url":
                url_obj = part.get("image_url", {})
                url = url_obj["url"] if isinstance(url_obj, dict) else str(url_obj)
                img = _decode_image_from_url(url)
                pil_images.append(img)
                new_parts.append({"type": "image", "image": img})
            elif ptype == "image" and "image" in part:
                img = part["image"]
                if isinstance(img, str):
                    img = _decode_image_from_url(img)
                pil_images.append(img)
                new_parts.append({"type": "image", "image": img})
        qwen_msgs.append({"role": role, "content": new_parts})
    return qwen_msgs, pil_images


def _sample_logits_torch(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """Clean host top-p / greedy sampling over ``logits`` (shape ``[1, vocab]`` or ``[vocab]``)."""
    flat = logits.float().reshape(-1)
    if temperature <= 0.0:
        return torch.argmax(flat, dim=-1).reshape(1, 1)
    probs = torch.softmax(flat / float(temperature), dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        mask = (cdf - sorted_probs) > float(top_p)
        sorted_probs = sorted_probs.masked_fill(mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-12)
        choice = torch.multinomial(sorted_probs, num_samples=1)
        return sorted_idx[choice].reshape(1, 1)
    return torch.multinomial(probs, num_samples=1).reshape(1, 1)


@dataclass
class Qwen3VLBlackholeConfig:
    model_id: str = "Qwen/Qwen3-VL-4B-Instruct"
    max_seq_len: int = 8192
    page_block_size: int = 32
    page_max_num_blocks: int = 1024
    use_tt_vision: bool = True
    enable_trace: bool = True
    on_device_sampling: bool = True
    trace_region_size: int = 64 * 1024 * 1024
    dtype: str = "bfloat8_b"
    num_chips: int = 1  # 1 (single P300c ASIC) or 2 (1x2 TP across a full P300c board)


class Qwen3VLBlackholeEngine:
    """Thread-safe 1-chip or 2-chip TP Blackhole ``Qwen3-VL`` multimodal generator."""

    def __init__(self, cfg: Qwen3VLBlackholeConfig, mesh_device=None) -> None:
        _ensure_tt_metal_on_path()
        self.cfg = cfg
        self._lock = threading.Lock()
        self._owns_device = mesh_device is None
        self._fabric_enabled = False

        if cfg.num_chips not in (1, 2):
            raise ValueError(f"Qwen3VLBlackholeConfig.num_chips must be 1 or 2, got {cfg.num_chips}")

        # Configure tt-metal ModelArgs environment for Qwen3-VL on P150 (1-chip) or N300/P300c (1x2 TP)
        os.environ["HF_MODEL"] = cfg.model_id
        os.environ["MESH_DEVICE"] = "N300" if cfg.num_chips == 2 else os.environ.get("MESH_DEVICE", "P150")
        os.environ.setdefault("TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES", "0")
        repo_cache = Path(__file__).resolve().parents[2] / ".run" / "tt_vlm_cache"
        repo_cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TT_CACHE_PATH", str(repo_cache))

        from transformers import AutoProcessor, logging as transformers_logging
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

        from models.demos.qwen3_vl.tt.common import (
            PagedAttentionConfig,
            get_hf_visual,
            get_pad_embedding,
        )
        from models.demos.qwen3_vl.tt.generator import Generator
        from models.demos.qwen3_vl.tt.model import DropInVisionTransformer, Transformer
        from models.demos.qwen3_vl.tt.model_config import VisionModelArgs
        from models.tt_transformers.tt.model_config import DecodersPrecision, ModelArgs

        transformers_logging.set_verbosity_error()

        if mesh_device is None:
            if cfg.num_chips > 1:
                ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
                self._fabric_enabled = True
            mesh_device = ttnn.open_mesh_device(
                ttnn.MeshShape(1, cfg.num_chips),
                trace_region_size=cfg.trace_region_size,
                l1_small_size=24576,
            )
        self.mesh_device = mesh_device

        tt_dtype = ttnn.bfloat8_b if cfg.dtype == "bfloat8_b" else ttnn.bfloat16
        optimizations = lambda ma: DecodersPrecision.performance(ma.n_layers, ma.model_name)

        self.model_args = ModelArgs(
            mesh_device,
            instruct=True,
            max_batch_size=1,
            optimizations=optimizations,
            max_seq_len=cfg.max_seq_len,
        )
        self.model_args.use_qk_fused = False

        state_dict = self.model_args.load_state_dict()
        self.paged_attention_config = PagedAttentionConfig(
            block_size=cfg.page_block_size,
            max_num_blocks=cfg.page_max_num_blocks,
        )
        self.model = Transformer(
            args=self.model_args,
            mesh_device=mesh_device,
            dtype=tt_dtype,
            state_dict=state_dict,
            weight_cache_path=self.model_args.weight_cache_path(tt_dtype),
            paged_attention_config=self.paged_attention_config,
        )
        self.tt_kv_cache = [layer.attention.layer_past for layer in self.model.layers]
        self.processor = AutoProcessor.from_pretrained(self.model_args.CKPT_DIR)
        self.tokenizer = self.model_args.tokenizer

        self.generator = Generator(
            self.model,
            self.model_args,
            mesh_device,
            processor=self.processor,
            tokenizer=self.tokenizer,
        )

        # Load reference HF model for token embeddings, mRoPE index calculation, and patch_embed
        hf_cfg = Qwen3VLForConditionalGeneration.config_class.from_pretrained(self.model_args.CKPT_DIR)
        self.reference_model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_args.CKPT_DIR,
            config=hf_cfg,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        self.reference_model.eval()

        hf_visual = get_hf_visual(self.reference_model)
        # transformers >=5.22 compatibility shim: DropInVisionTransformer calls
        # reference_model.fast_pos_embed_interpolate(grid_thw).
        if not hasattr(hf_visual, "fast_pos_embed_interpolate"):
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

        if cfg.use_tt_vision:
            vision_args = VisionModelArgs(
                mesh_device,
                max_batch_size=1,
                max_seq_len=cfg.max_seq_len,
                optimizations=DecodersPrecision.accuracy(hf_cfg.vision_config.depth, self.model_args.CKPT_DIR),
            )
            vision_args.hf_config.vision_config.depth = hf_cfg.vision_config.depth
            self.visual_model = DropInVisionTransformer(
                hf_visual,
                vision_args,
                debug=False,
            )
            from tt_lerobot.rewards.qwen3_vl_prefill import install_vit_window_mask_wrapper

            install_vit_window_mask_wrapper(self.visual_model, mesh_device)
        else:
            self.visual_model = hf_visual

        self.pad_token_id = (
            self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        )
        self.pad_embedding_tt = get_pad_embedding(self.reference_model, self.pad_token_id, self.model_args)
        self._vision_warmed = False

        # Build sequential page table [1, max_num_blocks]
        self.page_table = torch.arange(cfg.page_max_num_blocks, dtype=torch.int32).reshape(1, -1)

    def close(self) -> None:
        if self._owns_device and self.mesh_device is not None:
            ttnn.close_mesh_device(self.mesh_device)
            self.mesh_device = None
            if self._fabric_enabled:
                ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
                self._fabric_enabled = False

    def _encode_visual_single_user(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> Tuple[ttnn.Tensor, Optional[List[ttnn.Tensor]]]:
        """Run Blackhole VisionTransformer over 1 or more images belonging to a single prompt."""
        if not self.cfg.use_tt_vision:
            with torch.no_grad():
                out = self.visual_model(pixel_values.to(self.reference_model.dtype), grid_thw=image_grid_thw)
                if isinstance(out, tuple):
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
                    ttnn.from_torch(d.to(torch.bfloat16), device=self.mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
                    for d in ds
                ]
                if ds is not None
                else None
            )
            return img_tt, ds_tt

        if image_grid_thw.shape[0] == 1:
            return self.visual_model.forward_single_user(pixel_values, grid_thw=image_grid_thw)

        # Multi-image: process each image independently through forward_single_user (preserving
        # per-image vision attention isolation) and concat along sequence dim 0.
        img_parts: List[ttnn.Tensor] = []
        ds_parts: Optional[List[List[ttnn.Tensor]]] = None
        offset = 0
        for idx in range(image_grid_thw.shape[0]):
            g = image_grid_thw[idx : idx + 1]
            n_pix = int(g.prod().item())
            pv = pixel_values[offset : offset + n_pix]
            offset += n_pix
            emb, ds = self.visual_model.forward_single_user(pv, grid_thw=g)
            img_parts.append(emb)
            if ds is not None:
                if ds_parts is None:
                    ds_parts = [[] for _ in range(len(ds))]
                for j, d in enumerate(ds):
                    ds_parts[j].append(d)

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

    @torch.no_grad()
    def generate_chat(
        self,
        messages: List[Dict[str, Any]],
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.9,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run one multimodal chat completion on Blackhole and return text + token counts + timing."""
        from models.demos.qwen3_vl.tt.common import (
            merge_vision_tokens_single_user_ttnn,
            multimodal_rope_single_user_from_hf,
            preprocess_inputs_prefill_single_user_ttnn,
        )

        t_start = time.perf_counter()
        qwen_msgs, pil_images = convert_openai_messages_to_qwen(messages)
        tmpl_kwargs = dict(chat_template_kwargs or {})
        text = self.processor.apply_chat_template(
            qwen_msgs, tokenize=False, add_generation_prompt=True, **tmpl_kwargs
        )
        proc_inputs = self.processor(
            text=[text],
            images=pil_images if pil_images else None,
            padding=True,
            return_tensors="pt",
        )

        user_input_ids = proc_inputs.input_ids[0]
        user_attention_mask = proc_inputs.attention_mask[0]
        has_images = "pixel_values" in proc_inputs and proc_inputs.pixel_values is not None and len(pil_images) > 0
        image_grid_thw = proc_inputs.image_grid_thw if has_images else None

        with self._lock:
            # 1. Vision encoding on Blackhole
            t_vis0 = time.perf_counter()
            if has_images and image_grid_thw is not None:
                image_embeds, deepstack_visual_embeds = self._encode_visual_single_user(
                    proc_inputs.pixel_values, image_grid_thw
                )
            else:
                image_embeds = ttnn.from_torch(
                    torch.tensor([], dtype=torch.bfloat16), device=self.mesh_device, dtype=ttnn.bfloat16
                )
                deepstack_visual_embeds = None
            vision_ms = (time.perf_counter() - t_vis0) * 1000.0

            # 2. Text embeddings + merge vision tokens
            user_text_embeds = self.reference_model.model.language_model.embed_tokens(user_input_ids.unsqueeze(0))
            user_text_embeds_tt = ttnn.from_torch(
                user_text_embeds.squeeze(0),
                device=self.mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    self.mesh_device, dims=(None, 1), mesh_shape=self.model_args.cluster_shape
                ),
            )
            input_embeds, deepstack_visual_embeds = merge_vision_tokens_single_user_ttnn(
                user_input_ids,
                user_text_embeds_tt,
                image_embeds,
                self.reference_model.config,
                deepstack_visual_embeds,
                self.model_args,
            )
            ttnn.deallocate(user_text_embeds_tt)
            ttnn.deallocate(image_embeds)

            # 3. Pad to power-of-2 prefill length + compute multimodal RoPE
            (
                input_prefill,
                deepstack_processed,
                decoding_pos,
                _prefill_len,
            ) = preprocess_inputs_prefill_single_user_ttnn(
                input_embeds,
                self.model_args,
                user_attention_mask,
                pad_embedding=self.pad_embedding_tt,
                deepstack_visual_embeds=deepstack_visual_embeds,
            )
            cos, sin, rope_deltas = multimodal_rope_single_user_from_hf(
                user_input_ids,
                image_grid_thw,
                self.reference_model,
                self.model_args,
                pad_token_id=self.pad_token_id,
            )

            # 4. Prefill on Blackhole
            page_table_user = self.generator._ttt_generator._get_prefill_user_page_table(
                self.page_table, self.tt_kv_cache, decoding_pos
            )
            t_prefill0 = time.perf_counter()
            logits = self.generator.prefill_forward_single_user_text(
                ttnn.unsqueeze(input_prefill, 0),
                page_table=page_table_user,
                user_id=0,
                last_token_idx=decoding_pos - 1,
                rot_mats=(cos, sin),
                kv_cache=self.tt_kv_cache,
                deepstack_visual_embeds=deepstack_processed,
            )
            prefill_ms = (time.perf_counter() - t_prefill0) * 1000.0

            ttnn.deallocate(input_prefill)
            if deepstack_processed is not None:
                for dsve in deepstack_processed:
                    ttnn.deallocate(dsve)

            # 5. Decode loop on Blackhole
            from models.common.sampling import SamplingParams

            self.generator.update_rope_deltas([int(rope_deltas.squeeze(0).item())])
            next_tok = _sample_logits_torch(logits, temperature=temperature, top_p=top_p)

            eos_ids = set(
                self.tokenizer.eos_token_id
                if isinstance(self.tokenizer.eos_token_id, list)
                else [self.tokenizer.eos_token_id]
            )
            im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
            if isinstance(im_end_id, int) and im_end_id >= 0:
                eos_ids.add(im_end_id)

            generated_ids: List[int] = []
            first_id = int(next_tok.item())
            if first_id not in eos_ids:
                generated_ids.append(first_id)

            use_device_sampling = bool(
                self.cfg.on_device_sampling and getattr(self.model, "_supports_on_device_sampling", False)
            )
            if use_device_sampling:
                if temperature <= 0.0:
                    device_sampling_params = SamplingParams(temperature=0.0, top_k=-1, top_p=1.0)
                else:
                    device_sampling_params = SamplingParams(
                        temperature=float(temperature), top_k=-1, top_p=float(top_p)
                    )
            else:
                device_sampling_params = None

            current_pos = torch.tensor([decoding_pos], dtype=torch.long)
            t_dec0 = time.perf_counter()
            step_idx = 0
            while len(generated_ids) < max_new_tokens and first_id not in eos_ids:
                step_out, _ = self.generator.decode_forward(
                    next_tok,
                    current_pos,
                    enable_trace=self.cfg.enable_trace,
                    page_table=self.page_table,
                    kv_cache=self.tt_kv_cache,
                    sampling_params=device_sampling_params,
                    reload_inputs=True,
                    reload_page_table=False,
                    reload_sampling_params=use_device_sampling,
                    reset_sampling_state=use_device_sampling and step_idx == 0,
                )
                step_idx += 1
                if use_device_sampling:
                    next_tok = step_out.reshape(1, 1)
                else:
                    next_tok = _sample_logits_torch(step_out, temperature=temperature, top_p=top_p)
                tok_id = int(next_tok.item())
                if tok_id in eos_ids:
                    break
                generated_ids.append(tok_id)
                current_pos += 1
            decode_s = max(time.perf_counter() - t_dec0, 1e-6)

        reply_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "text": reply_text,
            "prompt_tokens": int(decoding_pos),
            "completion_tokens": len(generated_ids),
            "vision_ms": vision_ms,
            "prefill_ms": prefill_ms,
            "decode_tok_s": len(generated_ids) / decode_s if generated_ids else 0.0,
            "total_ms": total_ms,
        }
