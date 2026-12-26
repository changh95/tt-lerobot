"""Blackhole TTML/TTNN inference engines attaching cleanly to unmodified LeRobot policies.

Calling ``attach_tt_inference(policy)`` replaces ``policy.model.sample_actions`` on an
unmodified ``SmolVLAPolicy`` or ``PI05Policy`` with KV-cached Euler denoising executed on
Tenstorrent Blackhole (including ``RTC mode='trained'`` hard-prefix conditioning for π0.5).

Because the policy instance remains a genuine ``PreTrainedPolicy`` with its unmodified
``config``, processors, and RTC contract, it plugs directly into unmodified LeRobot
``PolicyRunner``, ``SessionWorker``, ``PolicyServer`` (Zenoh), and ``lerobot-eval``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import ttml
import ttnn

from tt_lerobot.models.act_ttml import ACTTTML, ACTTTMLConfig, extract_act_inputs
from tt_lerobot.models.diffusion_ttml import DiffusionTTMLConfig, DiffusionUnet1dTTML
from tt_lerobot.models.pi0_ttml import PI0FlowMatchingTTML, PI0TTMLConfig
from tt_lerobot.models.pi05_ttml import PI05FlowMatchingTTML, PI05TTMLConfig
from tt_lerobot.models.siglip_ttnn import SigLIPVisionTTNN
from tt_lerobot.models.smolvla_ttml import SmolVLAFlowMatchingTTML, SmolVLATTMLConfig
from tt_lerobot.ops.attention import make_attention_mask_tensor
from tt_lerobot.ops.rope import build_hf_rope_cos_sin


def _upload_bf16(arr: np.ndarray) -> ttml.autograd.Tensor:
    t = ttml.autograd.Tensor.from_numpy(
        np.array(arr, dtype=np.float32, copy=True, order="C"),
        ttnn.Layout.TILE,
        ttnn.DataType.BFLOAT16,
    )
    t.set_requires_grad(False)
    return t


class TTSmolVLAInferenceEngine:
    """KV-cached Blackhole Euler denoiser (+ on-device ``ttnn`` SigLIP) for unmodified ``SmolVLAPolicy``."""

    def __init__(self, pt_policy, *, use_tt_vision: bool = True) -> None:
        self.pt_policy = pt_policy
        self.use_tt_vision = use_tt_vision
        self.tt_cfg = SmolVLATTMLConfig.from_smolvla_policy(pt_policy)
        self.tt_model = SmolVLAFlowMatchingTTML(self.tt_cfg)
        self.tt_model.load_from_smolvla_policy(pt_policy)
        self.tt_model.eval()
        for p in self.tt_model.parameters().values():
            p.set_requires_grad(False)
        self.tt_vision: Optional[SigLIPVisionTTNN] = (
            SigLIPVisionTTNN.from_smolvla_policy(pt_policy) if use_tt_vision else None
        )

    @torch.no_grad()
    def sample_actions(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        noise=None,
        **kwargs,
    ) -> torch.Tensor:
        from lerobot.policies.common.flow_matching import euler_integrate
        from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding, make_att_2d_masks

        m = self.pt_policy.model
        vwe = m.vlm_with_expert
        cfg = self.pt_policy.config
        bsize = state.shape[0]
        device = state.device
        seq_s = cfg.chunk_size

        if noise is None:
            noise = m.sample_noise((bsize, seq_s, cfg.max_action_dim), device)
        else:
            noise = noise.to(device=device, dtype=torch.float32)

        # 1. Image embeddings (batched on Blackhole ttnn SigLIP when enabled) + language token embeddings
        img_embs_list: List[torch.Tensor]
        if self.tt_vision is not None and len(images) > 0:
            stacked = torch.cat(list(images), dim=0)
            all_img_embs = self.tt_vision(stacked)
            img_embs_list = list(all_img_embs.split([int(im.shape[0]) for im in images], dim=0))
        else:
            img_embs_list = [vwe.embed_image(img).float() for img in images]

        embs = []
        pad_masks = []
        att_masks: List[int] = []
        for img, img_emb, img_mask in zip(images, img_embs_list, img_masks, strict=False):
            if m.add_image_special_tokens:
                start_tok = (
                    vwe.embed_language_tokens(m.global_image_start_token.to(img.device))
                    .unsqueeze(0)
                    .expand(bsize, -1, -1)
                )
                embs.append(start_tok.float())
                pad_masks.append(torch.ones((bsize, start_tok.shape[1]), dtype=torch.bool))
                att_masks += [0] * start_tok.shape[1]

            img_emb = img_emb * math.sqrt(img_emb.shape[-1])
            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, img_emb.shape[1]))
            att_masks += [0] * img_emb.shape[1]

            if m.add_image_special_tokens:
                end_tok = (
                    vwe.embed_language_tokens(m.image_end_token.to(img.device))
                    .unsqueeze(0)
                    .expand(bsize, -1, -1)
                )
                embs.append(end_tok.float())
                pad_masks.append(torch.ones((bsize, end_tok.shape[1]), dtype=torch.bool))
                att_masks += [0] * end_tok.shape[1]

        lang_emb = vwe.embed_language_tokens(lang_tokens).float()
        lang_emb = lang_emb * math.sqrt(lang_emb.shape[-1])
        embs.append(lang_emb)
        pad_masks.append(lang_masks.bool())
        att_masks += [0] * lang_emb.shape[1]

        frozen_prefix_np = torch.cat(embs, dim=1).cpu().numpy().astype(np.float32)

        pad_masks.append(torch.ones((bsize, 1), dtype=torch.bool))
        att_masks += [1]
        prefix_pad_masks = torch.cat(pad_masks, dim=1)
        prefix_att_masks = torch.tensor(att_masks, dtype=torch.bool)[None, :].expand(bsize, -1)

        pad_tail_len = 0
        if cfg.prefix_length > 0 and prefix_pad_masks.shape[1] < cfg.prefix_length:
            pad_tail_len = cfg.prefix_length - prefix_pad_masks.shape[1]
            prefix_pad_masks = torch.cat(
                [prefix_pad_masks, torch.zeros((bsize, pad_tail_len), dtype=torch.bool)], dim=1
            )
            prefix_att_masks = torch.cat(
                [prefix_att_masks, torch.zeros((bsize, pad_tail_len), dtype=torch.bool)], dim=1
            )

        seq_p = prefix_pad_masks.shape[1]
        prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks).cpu().numpy()
        prefix_pos = (torch.cumsum(prefix_pad_masks, dim=1) - 1).clamp_min(0).cpu().numpy()

        suffix_pad_masks = torch.ones((bsize, seq_s), dtype=torch.bool)
        suffix_att_masks = torch.ones((bsize, seq_s), dtype=torch.bool)
        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(bsize, seq_s, seq_p)
        suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2).cpu().numpy()
        cross_att_2d = prefix_pad_2d.cpu().numpy()

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        exp_pos = (prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1).cpu().numpy()
        exp_pos_local = exp_pos - exp_pos.min(axis=1, keepdims=True)

        head_dim = self.tt_cfg.head_dim
        cos_prefix, sin_prefix = build_hf_rope_cos_sin(prefix_pos, head_dim, 10_000.0)
        cos_exp, sin_exp = build_hf_rope_cos_sin(exp_pos, head_dim, 10_000.0)
        cos_exp_local, sin_exp_local = build_hf_rope_cos_sin(exp_pos_local, head_dim, 10_000.0)
        mask_prefix = make_attention_mask_tensor(prefix_att_2d)
        mask_full = make_attention_mask_tensor(full_att_2d)
        mask_cross = make_attention_mask_tensor(cross_att_2d)

        prefix_pad_tail = (
            _upload_bf16(np.zeros((bsize, 1, pad_tail_len, self.tt_cfg.vlm_hidden_size), dtype=np.float32))
            if pad_tail_len > 0
            else None
        )

        # 2. Run 16-layer VLM prefix ONCE on Blackhole and cache K/V
        vlm_kv_cache = self.tt_model.compute_vlm_kv_cache(
            frozen_prefix_embs=_upload_bf16(frozen_prefix_np[:, None, :, :]),
            state=_upload_bf16(state.float().cpu().numpy()[:, None, None, :]),
            mask_prefix=mask_prefix,
            cos_prefix=cos_prefix,
            sin_prefix=sin_prefix,
            prefix_pad_tail=prefix_pad_tail,
        )

        # 3. Euler integration (supports chunk mode AND on-device Blackhole RTC mode='guided' VJP)
        rtc_guided = bool(
            hasattr(m, "_rtc_enabled")
            and m._rtc_enabled()
            and m.rtc_processor is not None
            and getattr(m.rtc_processor.rtc_config, "mode", "guided") == "guided"
            and kwargs.get("prev_chunk_left_over") is not None
        )

        def _denoise_tt(x_t_tt: ttml.autograd.Tensor, current_timestep: torch.Tensor) -> ttml.autograd.Tensor:
            time_emb = create_sinusoidal_pos_embedding(
                current_timestep,
                self.tt_cfg.expert_hidden_size,
                cfg.min_period,
                cfg.max_period,
                device=torch.device("cpu"),
            ).float()
            time_emb_np = (
                time_emb[:, None, :].expand(bsize, seq_s, self.tt_cfg.expert_hidden_size).numpy().astype(np.float32)
            )
            return self.tt_model.denoise_step(
                noisy_actions=x_t_tt,
                time_emb=_upload_bf16(time_emb_np[:, None, :, :]),
                vlm_kv_cache=vlm_kv_cache,
                mask_full=mask_full,
                mask_cross=mask_cross,
                cos_exp=cos_exp,
                sin_exp=sin_exp,
                cos_exp_local=cos_exp_local,
                sin_exp_local=sin_exp_local,
                enable_grad=rtc_guided,
            )

        if rtc_guided:
            from tt_lerobot.serve.rtc_guided import make_tt_rtc_guided_step

            step_fn = make_tt_rtc_guided_step(
                _denoise_tt,
                rtc_processor=m.rtc_processor,
                prev_chunk_left_over=kwargs.get("prev_chunk_left_over"),
                inference_delay=kwargs.get("inference_delay"),
                execution_horizon=kwargs.get("execution_horizon"),
                device=device,
            )
        else:
            def step_fn(input_x_t: torch.Tensor, current_timestep: torch.Tensor) -> torch.Tensor:
                tt_v = _denoise_tt(_upload_bf16(input_x_t.float().cpu().numpy()[:, None, :, :]), current_timestep)
                v_np = tt_v.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :]
                return torch.from_numpy(v_np).to(device=device, dtype=torch.float32)

        return euler_integrate(
            step_fn,
            noise,
            cfg.num_steps,
            rtc_processor=m.rtc_processor,
            rtc_enabled=False,
            inference_delay=kwargs.get("inference_delay"),
            prev_chunk_left_over=kwargs.get("prev_chunk_left_over"),
            execution_horizon=kwargs.get("execution_horizon"),
        )


class TTPI05InferenceEngine:
    """KV-cached Blackhole Euler denoiser (+ on-device ``ttnn`` SigLIP-SO400M) for unmodified ``PI05Policy``."""

    def __init__(self, pt_policy, *, use_tt_vision: bool = True) -> None:
        self.pt_policy = pt_policy
        self.use_tt_vision = use_tt_vision
        self.tt_cfg = PI05TTMLConfig.from_pi05_policy(pt_policy, train_expert_only=True, include_vlm_layers=True)
        self.tt_model = PI05FlowMatchingTTML(self.tt_cfg)
        self.tt_model.load_from_pi05_policy(pt_policy)
        self.tt_model.eval()
        for p in self.tt_model.parameters().values():
            p.set_requires_grad(False)
        self.tt_vision: Optional[SigLIPVisionTTNN] = (
            SigLIPVisionTTNN.from_pi05_policy(pt_policy) if use_tt_vision else None
        )

    @torch.no_grad()
    def sample_actions(
        self,
        images,
        img_masks,
        tokens,
        masks,
        states=None,
        state_masks=None,
        noise=None,
        num_steps=None,
        **kwargs,
    ) -> torch.Tensor:
        from lerobot.policies.common.flow_matching import euler_integrate
        from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding, make_att_2d_masks
        from lerobot.policies.pi05.modeling_pi05 import _prepare_trained_rtc_prefix

        m = self.pt_policy.model
        cfg = self.pt_policy.config
        if num_steps is None:
            num_steps = cfg.num_inference_steps

        bsize = tokens.shape[0]
        device = tokens.device
        seq_s = cfg.chunk_size

        if noise is None:
            noise = m.sample_noise((bsize, seq_s, cfg.max_action_dim), device)
        else:
            noise = noise.to(device=device, dtype=torch.float32)

        # 1. Image embeddings (on-device Blackhole ttnn SigLIP-SO400M when enabled) + language prefix
        if self.tt_vision is not None and len(images) > 0 and all(im.ndim == 4 for im in images):
            orig_embed_image = m.paligemma_with_expert.embed_image
            m.paligemma_with_expert.embed_image = lambda _img, **kw: self.tt_vision(_img).to(dtype=_img.dtype)
            try:
                prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(
                    images, img_masks, tokens, masks, states, state_masks
                )
            finally:
                m.paligemma_with_expert.embed_image = orig_embed_image
        else:
            prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(
                images, img_masks, tokens, masks, states, state_masks
            )
        prefix_embs_np = prefix_embs.float().cpu().numpy().astype(np.float32)
        seq_p = prefix_pad_masks.shape[1]

        prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks).cpu().numpy()
        prefix_pos = (torch.cumsum(prefix_pad_masks, dim=1) - 1).clamp_min(0).cpu().numpy()

        suffix_pad_masks = torch.ones((bsize, seq_s), dtype=torch.bool)
        suffix_att_masks = torch.tensor([1] + [0] * (seq_s - 1), dtype=torch.bool)[None, :].expand(bsize, -1)
        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(bsize, seq_s, seq_p)
        suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        action_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2).cpu().numpy()

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        exp_pos = (prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1).cpu().numpy()

        head_dim = self.tt_cfg.head_dim
        cos_prefix, sin_prefix = build_hf_rope_cos_sin(prefix_pos, head_dim, 10_000.0)
        cos_exp, sin_exp = build_hf_rope_cos_sin(exp_pos, head_dim, 10_000.0)
        mask_prefix = make_attention_mask_tensor(prefix_att_2d)
        mask_action = make_attention_mask_tensor(action_att_2d)

        # 2. Run 18-layer PaliGemma-2B prefix ONCE on Blackhole and cache K/V
        vlm_kv_cache = self.tt_model.compute_vlm_kv_cache(
            prefix_embs=_upload_bf16(prefix_embs_np[:, None, :, :]),
            mask_prefix=mask_prefix,
            cos_prefix=cos_prefix,
            sin_prefix=sin_prefix,
        )

        # 3. Handle BOTH RTC mode='trained' (hard-prefix) AND RTC mode='guided' (on-device Blackhole VJP!)
        rtc_guided = False
        trained_prefix = trained_prefix_mask = None
        if m._rtc_enabled():
            if m.rtc_processor is None:
                raise ValueError("RTC is enabled in config but PI05Pytorch has no RTCProcessor")
            rtc_mode = m.rtc_processor.rtc_config.mode
            if rtc_mode == "trained":
                training_max_delay = int(getattr(cfg, "rtc_training_max_delay", 0))
                if training_max_delay <= 0:
                    raise ValueError(
                        "RTC mode='trained' requires a checkpoint trained with policy.rtc_training_max_delay > 0."
                    )
                trained_prefix, trained_prefix_mask = _prepare_trained_rtc_prefix(
                    noise,
                    kwargs.get("prev_chunk_left_over"),
                    int(kwargs.get("inference_delay") or 0),
                    training_max_delay,
                )
            elif rtc_mode == "guided":
                rtc_guided = kwargs.get("prev_chunk_left_over") is not None
            else:
                raise ValueError(f"Unsupported RTC mode: {rtc_mode!r} (expected 'trained' or 'guided')")

        # 4. Euler integration (18-layer Gemma-300M AdaRMS Expert on Blackhole)
        expert_width = self.tt_cfg.expert_width

        def _denoise_tt(x_t_tt: ttml.autograd.Tensor, current_timestep: torch.Tensor) -> ttml.autograd.Tensor:
            time_emb_sin = create_sinusoidal_pos_embedding(
                current_timestep,
                expert_width,
                min_period=cfg.min_period,
                max_period=cfg.max_period,
                device=torch.device("cpu"),
            ).float()
            if time_emb_sin.ndim == 2:
                time_np = time_emb_sin.numpy()[:, None, None, :]
            else:
                time_np = time_emb_sin.numpy()[:, None, :, :]

            return self.tt_model.denoise_step(
                noisy_actions=x_t_tt,
                time_emb_sin=_upload_bf16(time_np),
                vlm_kv_cache=vlm_kv_cache,
                mask_action=mask_action,
                cos_exp=cos_exp,
                sin_exp=sin_exp,
                enable_grad=rtc_guided,
            )

        if rtc_guided:
            from tt_lerobot.serve.rtc_guided import make_tt_rtc_guided_step

            step_fn = make_tt_rtc_guided_step(
                _denoise_tt,
                rtc_processor=m.rtc_processor,
                prev_chunk_left_over=kwargs.get("prev_chunk_left_over"),
                inference_delay=kwargs.get("inference_delay"),
                execution_horizon=kwargs.get("execution_horizon"),
                device=device,
            )
        else:
            def step_fn(input_x_t: torch.Tensor, current_timestep: torch.Tensor) -> torch.Tensor:
                tt_v = _denoise_tt(_upload_bf16(input_x_t.float().cpu().numpy()[:, None, :, :]), current_timestep)
                v_np = tt_v.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :]
                return torch.from_numpy(v_np).to(device=device, dtype=torch.float32)

        return euler_integrate(
            step_fn,
            noise,
            num_steps,
            rtc_processor=m.rtc_processor,
            rtc_enabled=False,
            inference_delay=kwargs.get("inference_delay"),
            prev_chunk_left_over=kwargs.get("prev_chunk_left_over"),
            execution_horizon=kwargs.get("execution_horizon"),
            hard_prefix=trained_prefix,
            hard_prefix_mask=trained_prefix_mask,
            precompute_times=m.precompute_denoise_times,
        )


class TTPI0InferenceEngine:
    """KV-cached Blackhole Euler denoiser (+ on-device ``ttnn`` SigLIP-SO400M) for unmodified ``PI0Policy``."""

    def __init__(self, pt_policy, *, use_tt_vision: bool = True) -> None:
        self.pt_policy = pt_policy
        self.use_tt_vision = use_tt_vision
        self.tt_cfg = PI0TTMLConfig.from_pi0_policy(pt_policy, train_expert_only=True, include_vlm_layers=True)
        self.tt_model = PI0FlowMatchingTTML(self.tt_cfg)
        self.tt_model.load_from_pi0_policy(pt_policy)
        self.tt_model.eval()
        for p in self.tt_model.parameters().values():
            p.set_requires_grad(False)
        self.tt_vision: Optional[SigLIPVisionTTNN] = (
            SigLIPVisionTTNN.from_pi05_policy(pt_policy) if use_tt_vision else None
        )

    @torch.no_grad()
    def sample_actions(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        noise=None,
        num_steps=None,
        **kwargs,
    ) -> torch.Tensor:
        from lerobot.policies.common.flow_matching import euler_integrate
        from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding, make_att_2d_masks

        m = self.pt_policy.model
        cfg = self.pt_policy.config
        if num_steps is None:
            num_steps = cfg.num_inference_steps
        bsize = lang_tokens.shape[0]
        device = lang_tokens.device
        seq_s = cfg.chunk_size
        if noise is None:
            noise = m.sample_noise((bsize, seq_s, cfg.max_action_dim), device)
        else:
            noise = noise.to(device=device, dtype=torch.float32)

        if self.tt_vision is not None and len(images) > 0 and all(im.ndim == 4 for im in images):
            orig_embed_image = m.paligemma_with_expert.embed_image
            m.paligemma_with_expert.embed_image = lambda _img, **kw: self.tt_vision(_img).to(dtype=_img.dtype)
            try:
                prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(images, img_masks, lang_tokens, lang_masks)
            finally:
                m.paligemma_with_expert.embed_image = orig_embed_image
        else:
            prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(images, img_masks, lang_tokens, lang_masks)

        seq_p = prefix_pad_masks.shape[1]
        prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks).cpu().numpy()
        prefix_pos = (torch.cumsum(prefix_pad_masks, dim=1) - 1).clamp_min(0).cpu().numpy()

        suffix_pad_masks = torch.ones((bsize, 1 + seq_s), dtype=torch.bool)
        suffix_att_masks = torch.tensor([1, 1] + [0] * (seq_s - 1), dtype=torch.bool)[None, :].expand(bsize, -1)
        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(bsize, 1 + seq_s, seq_p)
        suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        suffix_full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2).cpu().numpy()
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        exp_pos = (prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1).cpu().numpy()

        head_dim = self.tt_cfg.head_dim
        cos_p, sin_p = build_hf_rope_cos_sin(prefix_pos, head_dim, 10_000.0)
        cos_e, sin_e = build_hf_rope_cos_sin(exp_pos, head_dim, 10_000.0)
        mask_p = make_attention_mask_tensor(prefix_att_2d)
        mask_s = make_attention_mask_tensor(suffix_full_att_2d)

        vlm_kv_cache = self.tt_model.compute_vlm_kv_cache(
            prefix_embs=_upload_bf16(prefix_embs.float().cpu().numpy()[:, None, :, :]),
            mask_prefix=mask_p,
            cos_prefix=cos_p,
            sin_prefix=sin_p,
        )
        state_tt = _upload_bf16(state.float().cpu().numpy()[:, None, None, :])
        expert_width = self.tt_cfg.expert_width
        rtc_guided = bool(
            hasattr(m, "_rtc_enabled")
            and m._rtc_enabled()
            and m.rtc_processor is not None
            and getattr(m.rtc_processor.rtc_config, "mode", "guided") == "guided"
            and kwargs.get("prev_chunk_left_over") is not None
        )

        def _denoise_tt(x_t_tt: ttml.autograd.Tensor, current_timestep: torch.Tensor) -> ttml.autograd.Tensor:
            from contextlib import nullcontext

            time_emb = create_sinusoidal_pos_embedding(
                current_timestep,
                expert_width,
                min_period=cfg.min_period,
                max_period=cfg.max_period,
                device=torch.device("cpu"),
            ).float()
            time_exp_np = time_emb[:, None, :].expand(bsize, seq_s, expert_width).numpy().astype(np.float32)
            grad_ctx = nullcontext() if rtc_guided else ttml.common.utils.no_grad()
            with grad_ctx:
                return self.tt_model(
                    state=state_tt,
                    noisy_actions=x_t_tt,
                    time_emb_expanded=_upload_bf16(time_exp_np[:, None, :, :]),
                    mask_suffix=mask_s,
                    cos_exp=cos_e,
                    sin_exp=sin_e,
                    precomputed_vlm_kv=vlm_kv_cache,
                )

        if rtc_guided:
            from tt_lerobot.serve.rtc_guided import make_tt_rtc_guided_step

            step_fn = make_tt_rtc_guided_step(
                _denoise_tt,
                rtc_processor=m.rtc_processor,
                prev_chunk_left_over=kwargs.get("prev_chunk_left_over"),
                inference_delay=kwargs.get("inference_delay"),
                execution_horizon=kwargs.get("execution_horizon"),
                device=device,
            )
        else:
            def step_fn(input_x_t: torch.Tensor, current_timestep: torch.Tensor) -> torch.Tensor:
                tt_v = _denoise_tt(_upload_bf16(input_x_t.float().cpu().numpy()[:, None, :, :]), current_timestep)
                v_np = tt_v.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :]
                return torch.from_numpy(v_np).to(device=device, dtype=torch.float32)

        return euler_integrate(
            step_fn,
            noise,
            num_steps,
            rtc_processor=m.rtc_processor,
            rtc_enabled=False,
            inference_delay=kwargs.get("inference_delay"),
            prev_chunk_left_over=kwargs.get("prev_chunk_left_over"),
            execution_horizon=kwargs.get("execution_horizon"),
        )


class TTACTInferenceEngine:
    """Blackhole ``ttml`` Transformer Encoder+Decoder inference engine for unmodified ``ACTPolicy``."""

    def __init__(self, pt_policy) -> None:
        self.pt_policy = pt_policy
        self.tt_cfg = ACTTTMLConfig.from_act_policy(pt_policy)
        self.tt_model = ACTTTML(self.tt_cfg)
        self.tt_model.load_from_act_policy(pt_policy)
        self.tt_model.eval()

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        inputs = extract_act_inputs(self.pt_policy, batch, training=False)
        with ttml.common.utils.no_grad():
            actions_hat, _, _ = self.tt_model(
                state=inputs["state"],
                env_state=inputs["env_state"],
                cam_features=inputs["cam_features"],
                cam_pos_embed=inputs["cam_pos_embed"],
                decoder_zeros=inputs["decoder_zeros"],
                enc_mask=inputs["enc_mask"],
                dec_self_mask=inputs["dec_self_mask"],
                dec_cross_mask=inputs["dec_cross_mask"],
                zero_latent=inputs["zero_latent"],
            )
        out_np = actions_hat.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :]
        return torch.from_numpy(np.array(out_np, dtype=np.float32, copy=True))


class TTDiffusionInferenceEngine:
    """Blackhole ``ttml`` 1D Conditional U-Net denoiser engine for unmodified ``DiffusionPolicy``."""

    def __init__(self, pt_policy) -> None:
        self.pt_policy = pt_policy
        self.tt_cfg = DiffusionTTMLConfig.from_diffusion_policy(pt_policy)
        self.tt_model = DiffusionUnet1dTTML(self.tt_cfg)
        self.tt_model.load_from_diffusion_policy(pt_policy)
        self.tt_model.eval()
        self._step_encoder = pt_policy.diffusion.unet.diffusion_step_encoder[0]

    @torch.no_grad()
    def unet_forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor | int,
        global_cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsize = int(x.shape[0])
        if not torch.is_tensor(timestep):
            ts = torch.full((bsize,), int(timestep), dtype=torch.long, device=x.device)
        elif timestep.ndim == 0:
            ts = timestep.expand(bsize).to(dtype=torch.long)
        else:
            ts = timestep.to(dtype=torch.long)
        step_sin = self._step_encoder(ts).float().cpu().numpy().astype(np.float32)  # [B, dsed]
        x_np = x.detach().float().cpu().numpy().astype(np.float32)  # [B, T, D]
        gc_np = (
            global_cond.detach().float().cpu().numpy().astype(np.float32)
            if global_cond is not None
            else None
        )
        with ttml.common.utils.no_grad():
            pred_tt = self.tt_model(
                _upload_bf16(x_np[:, None, :, :]),
                _upload_bf16(step_sin[:, None, None, :]),
                _upload_bf16(gc_np[:, None, None, :]) if gc_np is not None else None,
            )
        out_np = pred_tt.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :]
        return torch.from_numpy(np.array(out_np, dtype=np.float32, copy=True)).to(device=x.device, dtype=x.dtype)


class TTVQBeTInferenceEngine:
    """Blackhole ``ttml`` causal GPT engine for unmodified ``VQBeTPolicy``."""

    def __init__(self, pt_policy) -> None:
        from tt_lerobot.models.vqbet_ttml import VQBeTTTML, VQBeTTTMLConfig

        self.pt_policy = pt_policy
        self.tt_cfg = VQBeTTTMLConfig.from_vqbet_policy(pt_policy)
        self.tt_model = VQBeTTTML(self.tt_cfg)
        self.tt_model.load_from_vqbet_policy(pt_policy)
        self.tt_model.eval()
        self._mask_cache: Dict[Tuple[int, int], ttml.autograd.Tensor] = {}

    @torch.no_grad()
    def gpt_forward(self, input_tokens: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsize, seq_len, _ = input_tokens.shape
        key = (int(bsize), int(seq_len))
        if key not in self._mask_cache:
            causal = np.broadcast_to(np.tril(np.ones((seq_len, seq_len), dtype=bool))[None, :, :], (bsize, seq_len, seq_len)).copy()
            self._mask_cache[key] = make_attention_mask_tensor(causal)
        inp_np = input_tokens.detach().float().cpu().numpy().astype(np.float32)
        with ttml.common.utils.no_grad():
            out_tt = self.tt_model(_upload_bf16(inp_np[:, None, :, :]), self._mask_cache[key])
        out_np = out_tt.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :]
        return torch.from_numpy(np.array(out_np, dtype=np.float32, copy=True)).to(device=input_tokens.device, dtype=input_tokens.dtype)


class TTMultiTaskDiTInferenceEngine:
    """Blackhole ``ttml`` DiffusionTransformer engine for unmodified ``MultiTaskDiTPolicy`` (Diffusion & Flow Matching)."""

    def __init__(self, pt_policy) -> None:
        from tt_lerobot.models.dit_ttml import MultiTaskDiTTTML, MultiTaskDiTTTMLConfig

        self.pt_policy = pt_policy
        self.tt_cfg = MultiTaskDiTTTMLConfig.from_dit_policy(pt_policy)
        self.tt_model = MultiTaskDiTTTML(self.tt_cfg)
        self.tt_model.load_from_dit_policy(pt_policy)
        self.tt_model.eval()
        self._rope_cache: Dict[Tuple[int, int], Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]] = {}

    @torch.no_grad()
    def dit_forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        conditioning_vec: torch.Tensor,
    ) -> torch.Tensor:
        from tt_lerobot.models.dit_ttml import _dit_sinusoidal_pos_emb

        bsize, seq_len, _ = x.shape
        t_np = timestep.detach().float().cpu().numpy().reshape(-1)
        t_sin = _dit_sinusoidal_pos_emb(t_np, self.tt_cfg.timestep_embed_dim)
        x_np = x.detach().float().cpu().numpy().astype(np.float32)
        c_np = conditioning_vec.detach().float().cpu().numpy().astype(np.float32)

        cos, sin = None, None
        if self.tt_cfg.use_rope:
            key = (int(bsize), int(seq_len))
            if key not in self._rope_cache:
                head_dim = self.tt_cfg.hidden_size // self.tt_cfg.num_heads
                pos = np.broadcast_to(np.arange(seq_len, dtype=np.int64)[None, :], (bsize, seq_len)).copy()
                self._rope_cache[key] = build_hf_rope_cos_sin(pos, head_dim, self.tt_cfg.rope_base)
            cos, sin = self._rope_cache[key]

        with ttml.common.utils.no_grad():
            out_tt = self.tt_model(
                _upload_bf16(x_np[:, None, :, :]),
                _upload_bf16(t_sin),
                _upload_bf16(c_np[:, None, None, :]),
                cos,
                sin,
            )
        out_np = out_tt.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :]
        return torch.from_numpy(np.array(out_np, dtype=np.float32, copy=True)).to(device=x.device, dtype=x.dtype)


def attach_tt_inference(
    policy,
    *,
    engine: str = "ttml",
    backend: Any = None,
    backend_spec: Optional[str] = None,
    use_tt_vision: bool = True,
    fallback_engine: Any = None,
    weights_repo: Optional[str] = None,
    device_id: int = 0,
    dispatch: Optional[str] = None,
    **megakernel_kwargs: Any,
) -> Any:
    """Attach the appropriate Blackhole TTML/TTNN or persistent megakernel inference engine."""
    from .megakernel_adapter import (
        MEGAKERNEL_ONLY_POLICIES,
        TTUniversalMegakernelPolicy,
        attach_tt_megakernel,
    )
    from .tt_pi05_adapter import resolve_effective_engine

    if isinstance(policy, TTUniversalMegakernelPolicy):
        return policy

    policy_type = getattr(policy.config, "type", None)
    rtc_cfg = getattr(policy.config, "rtc_config", None)
    rtc_enabled = bool(rtc_cfg is not None and getattr(rtc_cfg, "enabled", False))
    rtc_trained = bool(rtc_enabled and getattr(rtc_cfg, "mode", None) == "trained")
    eff_engine = resolve_effective_engine(
        policy_type,
        engine,
        rtc_trained=rtc_trained,
        rtc_enabled=rtc_enabled,
        backend=backend,
        backend_spec=backend_spec,
        has_fallback=fallback_engine is not None,
    )
    if policy_type == "act":
        eng = TTACTInferenceEngine(policy)
        policy.predict_action_chunk = eng.predict_action_chunk
        policy._tt_inference_engine = eng
        return eng
    if policy_type == "diffusion":
        eng = TTDiffusionInferenceEngine(policy)
        policy.diffusion.unet.forward = eng.unet_forward
        policy._tt_inference_engine = eng
        return eng
    if policy_type == "vqbet":
        eng = TTVQBeTInferenceEngine(policy)
        policy.vqbet.policy.forward = eng.gpt_forward
        policy._tt_inference_engine = eng
        return eng
    if policy_type == "multi_task_dit":
        eng = TTMultiTaskDiTInferenceEngine(policy)
        policy.noise_predictor.forward = eng.dit_forward
        policy._tt_inference_engine = eng
        return eng
    if policy_type == "gaussian_actor":
        from tt_lerobot.rl.sac_ttml import attach_tt_gaussian_actor

        return attach_tt_gaussian_actor(policy)
    if policy_type == "tdmpc":
        from tt_lerobot.models.tdmpc_ttml import attach_tt_tdmpc

        return attach_tt_tdmpc(policy)
    if policy_type == "pi0":
        if eff_engine == "megakernel":
            return attach_tt_megakernel(
                policy,
                weights_repo=weights_repo,
                device_id=device_id,
                dispatch=dispatch,
                fallback_engine=fallback_engine,
                **megakernel_kwargs,
            )
        eng = TTPI0InferenceEngine(policy, use_tt_vision=use_tt_vision)
        policy.model.sample_actions = eng.sample_actions
        policy._tt_inference_engine = eng
        return eng
    if policy_type == "smolvla":
        if eff_engine == "megakernel":
            return attach_tt_megakernel(
                policy,
                weights_repo=weights_repo,
                device_id=device_id,
                dispatch=dispatch,
                fallback_engine=fallback_engine,
                **megakernel_kwargs,
            )
        eng = TTSmolVLAInferenceEngine(policy, use_tt_vision=use_tt_vision)
        policy.model.sample_actions = eng.sample_actions
        policy._tt_inference_engine = eng
        return eng
    if policy_type == "pi05":
        if eff_engine == "megakernel":
            from .tt_pi05_adapter import attach_tt_pi05_megakernel

            return attach_tt_pi05_megakernel(
                policy,
                backend=backend,
                backend_spec=backend_spec,
                checkpoint_path=weights_repo,
                fallback_engine=fallback_engine,
            )
        eng = TTPI05InferenceEngine(policy, use_tt_vision=use_tt_vision)
        policy.model.sample_actions = eng.sample_actions
        policy._tt_inference_engine = eng
        return eng
    if policy_type in MEGAKERNEL_ONLY_POLICIES:
        if eff_engine == "megakernel":
            return attach_tt_megakernel(
                policy,
                weights_repo=weights_repo,
                device_id=device_id,
                dispatch=dispatch,
                **megakernel_kwargs,
            )
        raise ValueError(
            f"Policy type {policy_type!r} uses a modular persistent Blackhole megakernel (no ttml engine). "
            "Pass engine='megakernel' or engine='auto'."
        )
    raise ValueError(f"Unsupported policy type for Blackhole inference engine: {policy_type!r}")
