"""Full 18-layer π0 (PaliGemma-2B + Gemma-300M standard-RMSNorm Action Expert) in TTML for Blackhole.

Matches upstream ``lerobot.policies.pi0.modeling_pi0.PI0Pytorch`` layer-for-layer with 1:1
HuggingFace safetensors compatibility:
  - 18-layer PaliGemma-2B text backbone (shared with ``pi05_ttml``)
  - 18-layer Gemma-300M Action Expert using standard ``GemmaRMSNorm`` + residual addition
    (unlike π0.5's AdaRMSNorm + gated residual)
  - Suffix = ``[state_proj(state), action_time_mlp_out(silu(action_time_mlp_in(concat([action_in_proj(x_t), time_emb]))))]``
    (length ``1 + chunk_size``), with ``action_out_proj`` applied to the last ``chunk_size`` tokens.
  - Supports frozen VLM KV-cache (fast training & Euler denoising), VLM LoRA, and FSDP.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import ttml
import ttnn
from ttml.common.utils import no_grad as ttml_no_grad
from ttml.modules import AbstractModuleBase, LinearLayer, LoraConfig, LoraModel, ModuleList

from tt_lerobot.models.pi05_ttml import (
    _GemmaAttnProjections,
    _PaliGemmaLayer,
    _get_gemma_norm,
    _get_linear,
    _set_gemma_norm,
    _set_linear,
)


def _upload_tensor_bf16(arr: np.ndarray, mapper=None) -> ttml.autograd.Tensor:
    t = ttml.autograd.Tensor.from_numpy(
        np.array(arr, dtype=np.float32, copy=True, order="C"),
        ttnn.Layout.TILE,
        ttnn.DataType.BFLOAT16,
        mapper,
    )
    t.set_requires_grad(False)
    return t
from tt_lerobot.ops.attention import make_attention_mask_tensor, vla_sdpa
from tt_lerobot.ops.mlp import GeGLUMLP
from tt_lerobot.ops.norms import GemmaRMSNorm
from tt_lerobot.ops.rope import apply_hf_rope, build_hf_rope_cos_sin


@dataclass(frozen=True)
class PI0TTMLConfig:
    """Architecture config mirrored from an upstream ``PI0Policy`` instance."""

    vlm_width: int = 2048
    vlm_mlp_dim: int = 16384
    expert_width: int = 1024
    expert_mlp_dim: int = 4096
    depth: int = 18
    num_heads: int = 8
    num_kv_heads: int = 1
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    rope_max_wavelength: float = 10_000.0
    max_state_dim: int = 32
    max_action_dim: int = 32
    chunk_size: int = 50
    min_period: float = 0.004
    max_period: float = 4.0
    train_expert_only: bool = True
    include_vlm_layers: bool = True

    @classmethod
    def from_pi0_policy(
        cls,
        policy,
        *,
        train_expert_only: Optional[bool] = None,
        include_vlm_layers: bool = True,
    ) -> "PI0TTMLConfig":
        from lerobot.policies.pi0.modeling_pi0 import get_gemma_config

        cfg = policy.config
        vlm_c = get_gemma_config(cfg.paligemma_variant)
        exp_c = get_gemma_config(cfg.action_expert_variant)
        return cls(
            vlm_width=int(vlm_c.width),
            vlm_mlp_dim=int(vlm_c.mlp_dim),
            expert_width=int(exp_c.width),
            expert_mlp_dim=int(exp_c.mlp_dim),
            depth=int(vlm_c.depth),
            num_heads=int(vlm_c.num_heads),
            num_kv_heads=int(vlm_c.num_kv_heads),
            head_dim=int(vlm_c.head_dim),
            rms_norm_eps=1e-6,
            rope_max_wavelength=10_000.0,
            max_state_dim=int(cfg.max_state_dim),
            max_action_dim=int(cfg.max_action_dim),
            chunk_size=int(cfg.chunk_size),
            min_period=float(cfg.min_period),
            max_period=float(cfg.max_period),
            train_expert_only=bool(cfg.train_expert_only if train_expert_only is None else train_expert_only),
            include_vlm_layers=include_vlm_layers,
        )


class _PI0ExpertLayer(AbstractModuleBase):
    """Standard Gemma-300M Action Expert block (``GemmaRMSNorm`` + residual add, no AdaRMS)."""

    def __init__(self, width: int, mlp_dim: int, q_out: int, kv_out: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.input_layernorm = GemmaRMSNorm(width, eps=eps)
        self.self_attn = _GemmaAttnProjections(width, q_out, kv_out)
        self.post_attention_layernorm = GemmaRMSNorm(width, eps=eps)
        self.mlp = GeGLUMLP(width, mlp_dim, has_bias=False, gelu_variant=ttnn.GeluVariant.Tanh)

    def forward(
        self,
        exp_h: ttml.autograd.Tensor,
        k_for_action: ttml.autograd.Tensor,
        v_for_action: ttml.autograd.Tensor,
        mask_suffix: ttml.autograd.Tensor,
        cos_exp: ttml.autograd.Tensor,
        sin_exp: ttml.autograd.Tensor,
        *,
        num_heads: int,
        num_kv_heads: int,
    ) -> ttml.autograd.Tensor:
        normed = self.input_layernorm(exp_h)
        q_exp = apply_hf_rope(
            ttml.ops.multi_head_utils.split_heads(self.self_attn.q_proj(normed), num_heads),
            cos_exp,
            sin_exp,
        )
        k_exp = apply_hf_rope(
            ttml.ops.multi_head_utils.split_heads(self.self_attn.k_proj(normed), num_kv_heads),
            cos_exp,
            sin_exp,
        )
        v_exp = ttml.ops.multi_head_utils.split_heads(self.self_attn.v_proj(normed), num_kv_heads)

        k_all = ttml.ops.reshape.concat([k_for_action, k_exp], dim=2)
        v_all = ttml.ops.reshape.concat([v_for_action, v_exp], dim=2)
        attn_exp = ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q_exp, k_all, v_all, mask_suffix))
        res1 = ttml.ops.binary.add(exp_h, self.self_attn.o_proj(attn_exp))
        return ttml.ops.binary.add(res1, self.mlp(self.post_attention_layernorm(res1)))


class PI0FlowMatchingTTML(AbstractModuleBase):
    """Full 18-layer π0 model (PaliGemma-2B + Gemma-300M standard-RMSNorm Action Expert) in TTML."""

    def __init__(self, config: PI0TTMLConfig) -> None:
        super().__init__()
        self.config = config
        q_out = config.num_heads * config.head_dim
        kv_out = config.num_kv_heads * config.head_dim

        self.state_proj = LinearLayer(config.max_state_dim, config.expert_width, has_bias=True)
        self.action_in_proj = LinearLayer(config.max_action_dim, config.expert_width, has_bias=True)
        self.action_time_mlp_in = LinearLayer(2 * config.expert_width, config.expert_width, has_bias=True)
        self.action_time_mlp_out = LinearLayer(config.expert_width, config.expert_width, has_bias=True)
        self.action_out_proj = LinearLayer(config.expert_width, config.max_action_dim, has_bias=True)

        if config.include_vlm_layers:
            self.vlm_layers = ModuleList(
                [
                    _PaliGemmaLayer(
                        width=config.vlm_width,
                        mlp_dim=config.vlm_mlp_dim,
                        q_out=q_out,
                        kv_out=kv_out,
                        eps=config.rms_norm_eps,
                    )
                    for _ in range(config.depth)
                ]
            )
        else:
            self.vlm_layers = None

        self.expert_layers = ModuleList(
            [
                _PI0ExpertLayer(
                    width=config.expert_width,
                    mlp_dim=config.expert_mlp_dim,
                    q_out=q_out,
                    kv_out=kv_out,
                    eps=config.rms_norm_eps,
                )
                for _ in range(config.depth)
            ]
        )
        self.expert_norm = GemmaRMSNorm(config.expert_width, eps=config.rms_norm_eps)
        self._vlm_has_trainable = False
        self._apply_freeze_policy()

    def _apply_freeze_policy(self) -> None:
        self._vlm_has_trainable = False
        for name, tensor in self.parameters().items():
            if "vlm_layers" in name and self.config.train_expert_only:
                tensor.set_requires_grad(False)
            else:
                tensor.set_requires_grad(True)
                if "vlm_layers" in name:
                    self._vlm_has_trainable = True

    def inject_vlm_lora(
        self,
        rank: int = 8,
        alpha: float = 16.0,
        target_modules: Optional[List[str]] = None,
        lora_dropout: float = 0.0,
    ) -> LoraModel:
        lora_cfg = LoraConfig(
            rank=rank,
            alpha=alpha,
            target_modules=target_modules or [r"vlm_layers\.\d+\.self_attn\.(q_proj|v_proj)$"],
            trainable_modules=[
                "expert_layers",
                "expert_norm",
                "state_proj",
                "action_in_proj",
                "action_time_mlp_in",
                "action_time_mlp_out",
                "action_out_proj",
            ],
            lora_dropout=lora_dropout,
        )
        wrapped = LoraModel(self, lora_cfg)
        self._vlm_has_trainable = True
        return wrapped

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    def load_from_pi0_policy(self, pt_policy) -> None:
        m = pt_policy.model
        pwe = m.paligemma_with_expert

        for attr in ("state_proj", "action_in_proj", "action_time_mlp_in", "action_time_mlp_out", "action_out_proj"):
            src = getattr(m, attr)
            _set_linear(
                getattr(self, attr),
                src.weight.detach().float().cpu().numpy(),
                src.bias.detach().float().cpu().numpy() if src.bias is not None else None,
            )

        if self.vlm_layers is not None:
            for i, dst_layer in enumerate(self.vlm_layers):
                src_layer = pwe.paligemma.model.language_model.layers[i]
                _set_gemma_norm(dst_layer.input_layernorm, src_layer.input_layernorm.weight.detach().float().cpu().numpy())
                _set_gemma_norm(dst_layer.post_attention_layernorm, src_layer.post_attention_layernorm.weight.detach().float().cpu().numpy())
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    _set_linear(getattr(dst_layer.self_attn, proj), getattr(src_layer.self_attn, proj).weight.detach().float().cpu().numpy())
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    _set_linear(getattr(dst_layer.mlp, proj), getattr(src_layer.mlp, proj).weight.detach().float().cpu().numpy())

        for i, dst_layer in enumerate(self.expert_layers):
            src_layer = pwe.gemma_expert.model.layers[i]
            _set_gemma_norm(dst_layer.input_layernorm, src_layer.input_layernorm.weight.detach().float().cpu().numpy())
            _set_gemma_norm(dst_layer.post_attention_layernorm, src_layer.post_attention_layernorm.weight.detach().float().cpu().numpy())
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                _set_linear(getattr(dst_layer.self_attn, proj), getattr(src_layer.self_attn, proj).weight.detach().float().cpu().numpy())
            for proj in ("gate_proj", "up_proj", "down_proj"):
                _set_linear(getattr(dst_layer.mlp, proj), getattr(src_layer.mlp, proj).weight.detach().float().cpu().numpy())

        _set_gemma_norm(self.expert_norm, pwe.gemma_expert.model.norm.weight.detach().float().cpu().numpy())

    def export_to_pi0_policy(self, pt_policy) -> None:
        m = pt_policy.model
        pwe = m.paligemma_with_expert
        with torch.no_grad():
            for attr in ("state_proj", "action_in_proj", "action_time_mlp_in", "action_time_mlp_out", "action_out_proj"):
                dst = getattr(m, attr)
                w, b = _get_linear(getattr(self, attr))
                dst.weight.copy_(torch.from_numpy(w).to(dtype=dst.weight.dtype))
                if b is not None and dst.bias is not None:
                    dst.bias.copy_(torch.from_numpy(b).to(dtype=dst.bias.dtype))
            if self.vlm_layers is not None:
                for i, src_layer in enumerate(self.vlm_layers):
                    dst_layer = pwe.paligemma.model.language_model.layers[i]
                    dst_layer.input_layernorm.weight.copy_(torch.from_numpy(_get_gemma_norm(src_layer.input_layernorm)))
                    dst_layer.post_attention_layernorm.weight.copy_(torch.from_numpy(_get_gemma_norm(src_layer.post_attention_layernorm)))
                    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                        w, _ = _get_linear(getattr(src_layer.self_attn, proj))
                        getattr(dst_layer.self_attn, proj).weight.copy_(torch.from_numpy(w))
                    for proj in ("gate_proj", "up_proj", "down_proj"):
                        w, _ = _get_linear(getattr(src_layer.mlp, proj))
                        getattr(dst_layer.mlp, proj).weight.copy_(torch.from_numpy(w))
            for i, src_layer in enumerate(self.expert_layers):
                dst_layer = pwe.gemma_expert.model.layers[i]
                dst_layer.input_layernorm.weight.copy_(torch.from_numpy(_get_gemma_norm(src_layer.input_layernorm)))
                dst_layer.post_attention_layernorm.weight.copy_(torch.from_numpy(_get_gemma_norm(src_layer.post_attention_layernorm)))
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    w, _ = _get_linear(getattr(src_layer.self_attn, proj))
                    getattr(dst_layer.self_attn, proj).weight.copy_(torch.from_numpy(w))
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    w, _ = _get_linear(getattr(src_layer.mlp, proj))
                    getattr(dst_layer.mlp, proj).weight.copy_(torch.from_numpy(w))
            pwe.gemma_expert.model.norm.weight.copy_(torch.from_numpy(_get_gemma_norm(self.expert_norm)))

    def compute_vlm_kv_cache(
        self,
        prefix_embs: ttml.autograd.Tensor,
        mask_prefix: ttml.autograd.Tensor,
        cos_prefix: ttml.autograd.Tensor,
        sin_prefix: ttml.autograd.Tensor,
    ) -> List[Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]]:
        if self.vlm_layers is None:
            raise RuntimeError("vlm_layers not instantiated")
        H_q = self.config.num_heads
        H_kv = self.config.num_kv_heads
        kv_list: List[Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]] = []
        vlm_h = prefix_embs
        with ttml_no_grad():
            for i, vlm_layer in enumerate(self.vlm_layers):
                normed = vlm_layer.input_layernorm(vlm_h)
                q = apply_hf_rope(ttml.ops.multi_head_utils.split_heads(vlm_layer.self_attn.q_proj(normed), H_q), cos_prefix, sin_prefix)
                k = apply_hf_rope(ttml.ops.multi_head_utils.split_heads(vlm_layer.self_attn.k_proj(normed), H_kv), cos_prefix, sin_prefix)
                v = ttml.ops.multi_head_utils.split_heads(vlm_layer.self_attn.v_proj(normed), H_kv)
                k.set_requires_grad(False)
                v.set_requires_grad(False)
                kv_list.append((k, v))
                if i < self.config.depth - 1:
                    attn = ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q, k, v, mask_prefix))
                    res1 = ttml.ops.binary.add(vlm_h, vlm_layer.self_attn.o_proj(attn))
                    vlm_h = ttml.ops.binary.add(res1, vlm_layer.mlp(vlm_layer.post_attention_layernorm(res1)))
        return kv_list

    def forward(
        self,
        state: ttml.autograd.Tensor,
        noisy_actions: ttml.autograd.Tensor,
        time_emb_expanded: ttml.autograd.Tensor,
        mask_suffix: ttml.autograd.Tensor,
        cos_exp: ttml.autograd.Tensor,
        sin_exp: ttml.autograd.Tensor,
        *,
        prefix_embs: Optional[ttml.autograd.Tensor] = None,
        mask_prefix: Optional[ttml.autograd.Tensor] = None,
        cos_prefix: Optional[ttml.autograd.Tensor] = None,
        sin_prefix: Optional[ttml.autograd.Tensor] = None,
        precomputed_vlm_kv: Optional[List[Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]]] = None,
    ) -> ttml.autograd.Tensor:
        """Predict flow velocity ``v_t`` of shape ``[B, 1, chunk_size, max_action_dim]``."""
        cfg = self.config
        H_q = cfg.num_heads
        H_kv = cfg.num_kv_heads

        # 1. Suffix = [state_proj(state), action_time_mlp(concat([action_in_proj(noisy_actions), time_emb]))]
        state_emb = self.state_proj(state)  # [B, 1, 1, expert_width]
        act_emb = self.action_in_proj(noisy_actions)  # [B, 1, chunk_size, expert_width]
        act_time_in = ttml.ops.reshape.concat([act_emb, time_emb_expanded], dim=3)
        act_time_emb = self.action_time_mlp_out(ttml.ops.unary.silu(self.action_time_mlp_in(act_time_in)))
        exp_h = ttml.ops.reshape.concat([state_emb, act_time_emb], dim=2)  # [B, 1, 1+chunk_size, expert_width]

        # 2. VLM K/V stream
        if precomputed_vlm_kv is not None:
            vlm_kv_stream = precomputed_vlm_kv
            live_vlm = False
        elif not self._vlm_has_trainable:
            assert prefix_embs is not None and mask_prefix is not None
            assert cos_prefix is not None and sin_prefix is not None
            vlm_kv_stream = self.compute_vlm_kv_cache(prefix_embs, mask_prefix, cos_prefix, sin_prefix)
            live_vlm = False
        else:
            assert self.vlm_layers is not None and prefix_embs is not None and mask_prefix is not None
            assert cos_prefix is not None and sin_prefix is not None
            vlm_kv_stream = None
            live_vlm = True

        # 3. 18-layer joint forward
        vlm_h = prefix_embs
        for i in range(cfg.depth):
            if live_vlm:
                vlm_layer = self.vlm_layers[i]
                vlm_normed = vlm_layer.input_layernorm(vlm_h)
                q_vlm = apply_hf_rope(ttml.ops.multi_head_utils.split_heads(vlm_layer.self_attn.q_proj(vlm_normed), H_q), cos_prefix, sin_prefix)
                k_vlm = apply_hf_rope(ttml.ops.multi_head_utils.split_heads(vlm_layer.self_attn.k_proj(vlm_normed), H_kv), cos_prefix, sin_prefix)
                v_vlm = ttml.ops.multi_head_utils.split_heads(vlm_layer.self_attn.v_proj(vlm_normed), H_kv)
                if i < cfg.depth - 1:
                    attn_vlm = ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q_vlm, k_vlm, v_vlm, mask_prefix))
                    res1 = ttml.ops.binary.add(vlm_h, vlm_layer.self_attn.o_proj(attn_vlm))
                    vlm_h = ttml.ops.binary.add(res1, vlm_layer.mlp(vlm_layer.post_attention_layernorm(res1)))
                k_for_action, v_for_action = k_vlm, v_vlm
            else:
                k_for_action, v_for_action = vlm_kv_stream[i]

            exp_h = self.expert_layers[i](
                exp_h,
                k_for_action,
                v_for_action,
                mask_suffix,
                cos_exp,
                sin_exp,
                num_heads=H_q,
                num_kv_heads=H_kv,
            )

        # 4. Final GemmaRMSNorm + slice last chunk_size action tokens + action_out_proj
        suffix_normed = self.expert_norm(exp_h)  # [B, 1, 1 + chunk_size, expert_width]
        seq_all = int(suffix_normed.shape()[2])
        action_tokens_h = ttml.ops.reshape.slice(suffix_normed, 2, 1, seq_all)
        return self.action_out_proj(action_tokens_h)


def extract_pi0_inputs(
    pt_policy,
    batch: Dict[str, torch.Tensor],
    noise: Optional[torch.Tensor] = None,
    time: Optional[torch.Tensor] = None,
    dp_mapper=None,
    sample_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Prepare Blackhole device tensors for one π0 training step via unmodified upstream preprocessing."""
    from lerobot.policies.common.flow_matching import FlowConvention, make_flow_matching_inputs
    from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding, make_att_2d_masks
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    m = pt_policy.model
    cfg = pt_policy.config
    with torch.no_grad():
        images, img_masks = pt_policy._preprocess_images(batch)
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        state = pt_policy.prepare_state(batch).float()
        actions = pt_policy.prepare_action(batch).float()
        bsize = actions.shape[0]
        seq_s = cfg.chunk_size

        if noise is None:
            noise = m.sample_noise(actions.shape, actions.device).float()
        else:
            noise = noise.float()
        if time is None:
            time = m.sample_time(bsize, actions.device).float()
        else:
            time = time.float()

        x_t, u_t, _ = make_flow_matching_inputs(actions, noise, time, convention=FlowConvention.NOISE_AT_ONE)
        prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(images, img_masks, lang_tokens, lang_masks)

        seq_p = prefix_pad_masks.shape[1]
        suffix_pad_masks = torch.ones((bsize, 1 + seq_s), dtype=torch.bool)
        suffix_att_masks = torch.tensor([1, 1] + [0] * (seq_s - 1), dtype=torch.bool)[None, :].expand(bsize, -1)
        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d = make_att_2d_masks(pad_masks, att_masks).cpu().numpy()
        pos_ids = (torch.cumsum(pad_masks, dim=1) - 1).clamp_min(0).cpu().numpy()

        time_emb = create_sinusoidal_pos_embedding(
            time,
            m.action_in_proj.out_features,
            min_period=cfg.min_period,
            max_period=cfg.max_period,
            device=actions.device,
        ).float()
        time_emb_exp = time_emb[:, None, :].expand(bsize, seq_s, -1).cpu().numpy().astype(np.float32)

        action_is_pad = batch.get("action_is_pad")
        if action_is_pad is not None:
            loss_mask_np = (~action_is_pad.bool()).float().cpu().numpy()[:, None, :, None]
            loss_mask_np = np.broadcast_to(loss_mask_np, (bsize, 1, seq_s, cfg.max_action_dim)).copy()
        else:
            loss_mask_np = np.ones((bsize, 1, seq_s, cfg.max_action_dim), dtype=np.float32)

    head_dim = int(m.paligemma_with_expert.paligemma.config.text_config.head_dim)
    cos_p, sin_p = build_hf_rope_cos_sin(pos_ids[:, :seq_p], head_dim, 10_000.0, mapper=dp_mapper)
    cos_e, sin_e = build_hf_rope_cos_sin(pos_ids[:, seq_p:], head_dim, 10_000.0, mapper=dp_mapper)
    mask_p = make_attention_mask_tensor(att_2d[:, :seq_p, :seq_p], mapper=dp_mapper)
    mask_s = make_attention_mask_tensor(att_2d[:, seq_p:, :], mapper=dp_mapper)

    dp_size = ttml.mesh().shape[1] if dp_mapper is not None else 1
    if sample_weights is not None:
        from tt_lerobot.train.train_utils import apply_sample_weights_to_loss_mask

        loss_mask_np, valid_per_shard = apply_sample_weights_to_loss_mask(loss_mask_np, sample_weights, dp_size)
    else:
        valid_per_shard = float(loss_mask_np.sum()) / float(dp_size)
    return {
        "prefix_embs": _upload_tensor_bf16(prefix_embs.float().cpu().numpy()[:, None, :, :], mapper=dp_mapper),
        "state": _upload_tensor_bf16(state.cpu().numpy()[:, None, None, :], mapper=dp_mapper),
        "noisy_actions": _upload_tensor_bf16(x_t.cpu().numpy()[:, None, :, :], mapper=dp_mapper),
        "time_emb_expanded": _upload_tensor_bf16(time_emb_exp[:, None, :, :], mapper=dp_mapper),
        "target_velocity": _upload_tensor_bf16(u_t.cpu().numpy()[:, None, :, :], mapper=dp_mapper),
        "loss_mask": _upload_tensor_bf16(loss_mask_np, mapper=dp_mapper),
        "valid_count_per_shard": valid_per_shard,
        "mask_prefix": mask_p,
        "mask_suffix": mask_s,
        "cos_prefix": cos_p,
        "sin_prefix": sin_p,
        "cos_exp": cos_e,
        "sin_exp": sin_e,
    }
