"""Full 16-layer SmolVLA Flow-Matching model in TTML (tt-train) for Tenstorrent Blackhole.

Matches upstream ``lerobot.policies.smolvla.modeling_smolvla.VLAFlowMatching`` and
``SmolVLMWithExpertModel`` layer-for-layer with 1:1 HuggingFace safetensors compatibility:
  - Frozen Vision Encoder (SigLIP + pixel-shuffle connector) + frozen token embeddings
    computed via unmodified upstream ``SmolVLAPolicy`` (online or pre-cached).
  - Full 16-layer SmolVLM2 text model + 16-layer Action Expert (alternating joint
    self-attention and cross-attention) running on Blackhole via ``ttml``.
  - Trainable ``state_proj``, ``action_in_proj``, ``action_out_proj``,
    ``action_time_mlp_in``, ``action_time_mlp_out``, full Action Expert, and optional
    ``ttml.modules.LoraModel`` adapters on VLM text layers.
  - Native HF half-split RoPE (``apply_hf_rope``, ADR-0005): zero Q/K weight permutation
    needed on load or export.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import ttml
import ttnn
from ttml.modules import AbstractModuleBase, LinearLayer, LoraConfig, LoraLinear, LoraModel, ModuleList, Parameter

from tt_lerobot.ops.attention import make_attention_mask_tensor, vla_sdpa
from tt_lerobot.ops.losses import masked_mse_loss
from tt_lerobot.ops.mlp import SwiGLUMLP
from tt_lerobot.ops.rope import apply_hf_rope, build_hf_rope_cos_sin


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SmolVLATTMLConfig:
    """Architecture config mirrored from an upstream ``SmolVLAPolicy`` instance."""

    vlm_hidden_size: int = 960
    vlm_intermediate_size: int = 2560
    expert_hidden_size: int = 720
    expert_intermediate_size: int = 2048
    num_vlm_layers: int = 16
    num_expert_layers: int = 16
    num_attention_heads: int = 15
    num_key_value_heads: int = 5
    head_dim: int = 64
    rms_norm_eps: float = 1e-5
    rope_max_wavelength: float = 10_000.0
    attention_mode: str = "cross_attn"
    self_attn_every_n_layers: int = 2
    max_state_dim: int = 32
    max_action_dim: int = 32
    chunk_size: int = 50
    min_period: float = 0.004
    max_period: float = 4.0
    prefix_length: int = -1
    train_expert_only: bool = True
    train_state_proj: bool = True

    @classmethod
    def from_smolvla_policy(cls, policy) -> "SmolVLATTMLConfig":
        vwe = policy.model.vlm_with_expert
        tc = vwe.config.text_config
        ec = vwe.lm_expert.config
        cfg = policy.config
        return cls(
            vlm_hidden_size=int(tc.hidden_size),
            vlm_intermediate_size=int(tc.intermediate_size),
            expert_hidden_size=int(vwe.expert_hidden_size),
            expert_intermediate_size=int(ec.intermediate_size),
            num_vlm_layers=int(vwe.num_vlm_layers),
            num_expert_layers=int(vwe.num_expert_layers),
            num_attention_heads=int(tc.num_attention_heads),
            num_key_value_heads=int(tc.num_key_value_heads),
            head_dim=int(tc.head_dim),
            rms_norm_eps=float(tc.rms_norm_eps),
            rope_max_wavelength=10_000.0,
            attention_mode=str(vwe.attention_mode),
            self_attn_every_n_layers=int(vwe.self_attn_every_n_layers),
            max_state_dim=int(cfg.max_state_dim),
            max_action_dim=int(cfg.max_action_dim),
            chunk_size=int(cfg.chunk_size),
            min_period=float(cfg.min_period),
            max_period=float(cfg.max_period),
            prefix_length=int(cfg.prefix_length),
            train_expert_only=bool(cfg.train_expert_only),
            train_state_proj=bool(cfg.train_state_proj),
        )


# ---------------------------------------------------------------------------
# Basic TTML Llama Sub-Blocks
# ---------------------------------------------------------------------------


class _LlamaRMSNorm(AbstractModuleBase):
    """Standard Llama RMSNorm: ``rms_norm(x) * weight``."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = Parameter(
            ttml.autograd.Tensor.from_numpy(
                np.ones((1, 1, 1, hidden_size), dtype=np.float32),
                ttnn.Layout.TILE,
                ttnn.DataType.BFLOAT16,
            )
        )

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        return ttml.ops.rmsnorm.rmsnorm(x, self.weight.tensor, self.eps)


class _AttentionProjections(AbstractModuleBase):
    """Separate Q/K/V/O linear projections matching HF LlamaAttention parameter names."""

    def __init__(
        self,
        q_in: int,
        kv_in: int,
        q_out: int,
        kv_out: int,
        o_out: int,
        has_bias: bool = False,
    ) -> None:
        super().__init__()
        self.q_proj = LinearLayer(q_in, q_out, has_bias=has_bias)
        self.k_proj = LinearLayer(kv_in, kv_out, has_bias=has_bias)
        self.v_proj = LinearLayer(kv_in, kv_out, has_bias=has_bias)
        self.o_proj = LinearLayer(q_out, o_out, has_bias=has_bias)


class _DecoderLayer(AbstractModuleBase):
    """Single Llama decoder layer (VLM or Action Expert) matching HF attribute names."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        q_out: int,
        kv_out: int,
        kv_in: int,
        rms_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.input_layernorm = _LlamaRMSNorm(hidden_size, eps=rms_norm_eps)
        self.self_attn = _AttentionProjections(
            q_in=hidden_size,
            kv_in=kv_in,
            q_out=q_out,
            kv_out=kv_out,
            o_out=hidden_size,
            has_bias=False,
        )
        self.post_attention_layernorm = _LlamaRMSNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = SwiGLUMLP(hidden_size, intermediate_size, has_bias=False)


# ---------------------------------------------------------------------------
# Full SmolVLA Flow-Matching Model in TTML
# ---------------------------------------------------------------------------


def _set_linear_weights(
    layer: AbstractModuleBase,
    weight_np: np.ndarray,
    bias_np: Optional[np.ndarray] = None,
) -> None:
    """Upload PyTorch [out, in] weight and optional [out] bias into a LinearLayer or LoraLinear."""
    dev = ttml.autograd.AutoContext.get_instance().get_device()
    out_f, in_f = weight_np.shape
    w_4d = np.array(weight_np, dtype=np.float32, copy=True, order="C").reshape(1, 1, out_f, in_f)
    layer.weight.tensor.set_value(
        ttnn.from_torch(
            torch.from_numpy(w_4d),
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.Layout.TILE,
            device=dev,
        )
    )
    if bias_np is not None and layer.bias is not None:
        b_4d = np.array(bias_np, dtype=np.float32, copy=True, order="C").reshape(1, 1, 1, out_f)
        layer.bias.tensor.set_value(
            ttnn.from_torch(
                torch.from_numpy(b_4d),
                dtype=ttnn.DataType.BFLOAT16,
                layout=ttnn.Layout.TILE,
                device=dev,
            )
        )


def _tensor_to_numpy_replicated(tensor: ttml.autograd.Tensor) -> np.ndarray:
    """Download a replicated parameter tensor from a 1-chip or multi-chip mesh (returns shard 0)."""
    m = ttml.maybe_mesh()
    if m is not None and m.num_devices() > 1:
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        composer = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0)
        raw = tensor.to_numpy(ttnn.DataType.FLOAT32, composer=composer)
        n_dev = m.num_devices()
        shard_len = raw.shape[0] // n_dev
        return raw[:shard_len]
    return tensor.to_numpy(ttnn.DataType.FLOAT32)


def _get_linear_weights(layer: AbstractModuleBase) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Download [out, in] weight (merging LoRA delta if wrapped in LoraLinear) and optional [out] bias."""
    out_f, in_f = layer.out_features, layer.in_features
    w_2d = _tensor_to_numpy_replicated(layer.weight.tensor).reshape(out_f, in_f)
    if isinstance(layer, LoraLinear):
        rank = int(layer.lora_A.tensor.shape()[-2])
        a = _tensor_to_numpy_replicated(layer.lora_A.tensor).reshape(rank, in_f)
        b = _tensor_to_numpy_replicated(layer.lora_B.tensor).reshape(out_f, rank)
        w_2d = w_2d + (b @ a) * float(layer.scaling)
    b_1d = None
    if layer.bias is not None:
        b_1d = _tensor_to_numpy_replicated(layer.bias.tensor).reshape(out_f)
    return w_2d.astype(np.float32), (b_1d.astype(np.float32) if b_1d is not None else None)


def _set_norm_weight(norm: _LlamaRMSNorm, weight_np: np.ndarray) -> None:
    dev = ttml.autograd.AutoContext.get_instance().get_device()
    w_4d = np.ascontiguousarray(weight_np, dtype=np.float32).reshape(1, 1, 1, norm.hidden_size)
    norm.weight.tensor.set_value(
        ttnn.from_torch(
            torch.from_numpy(w_4d),
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.Layout.TILE,
            device=dev,
        )
    )


def _get_norm_weight(norm: _LlamaRMSNorm) -> np.ndarray:
    return _tensor_to_numpy_replicated(norm.weight.tensor).reshape(norm.hidden_size).astype(np.float32)


class SmolVLAFlowMatchingTTML(AbstractModuleBase):
    """Full 16-layer SmolVLA Flow-Matching network running on Tenstorrent Blackhole via TTML."""

    def __init__(self, config: SmolVLATTMLConfig) -> None:
        super().__init__()
        self.config = config

        q_out = config.num_attention_heads * config.head_dim
        kv_out = config.num_key_value_heads * config.head_dim

        # Input / output action & state projections
        self.state_proj = LinearLayer(config.max_state_dim, config.vlm_hidden_size, has_bias=True)
        self.action_in_proj = LinearLayer(config.max_action_dim, config.expert_hidden_size, has_bias=True)
        self.action_out_proj = LinearLayer(config.expert_hidden_size, config.max_action_dim, has_bias=True)
        self.action_time_mlp_in = LinearLayer(
            config.expert_hidden_size * 2, config.expert_hidden_size, has_bias=True
        )
        self.action_time_mlp_out = LinearLayer(
            config.expert_hidden_size, config.expert_hidden_size, has_bias=True
        )

        # VLM text layers (16 Llama layers)
        self.vlm_layers = ModuleList(
            [
                _DecoderLayer(
                    hidden_size=config.vlm_hidden_size,
                    intermediate_size=config.vlm_intermediate_size,
                    q_out=q_out,
                    kv_out=kv_out,
                    kv_in=config.vlm_hidden_size,
                    rms_norm_eps=config.rms_norm_eps,
                )
                for _ in range(config.num_vlm_layers)
            ]
        )

        # Action Expert layers (alternating self-attn & cross-attn)
        expert_layers: List[_DecoderLayer] = []
        for layer_idx in range(config.num_expert_layers):
            is_cross = self._is_cross_attn_layer(layer_idx)
            kv_in = kv_out if is_cross else config.expert_hidden_size
            expert_layers.append(
                _DecoderLayer(
                    hidden_size=config.expert_hidden_size,
                    intermediate_size=config.expert_intermediate_size,
                    q_out=q_out,
                    kv_out=kv_out,
                    kv_in=kv_in,
                    rms_norm_eps=config.rms_norm_eps,
                )
            )
        self.expert_layers = ModuleList(expert_layers)
        self.expert_norm = _LlamaRMSNorm(config.expert_hidden_size, eps=config.rms_norm_eps)

        self._apply_freeze_policy()

    def _is_cross_attn_layer(self, layer_idx: int) -> bool:
        if "cross" not in self.config.attention_mode:
            return False
        n = self.config.self_attn_every_n_layers
        if n > 0 and layer_idx % n == 0:
            return False
        return True

    def _apply_freeze_policy(self) -> None:
        """Mirror SmolVLAPolicy's freeze policy (freeze VLM when train_expert_only=True)."""
        for name, tensor in self.parameters().items():
            if "vlm_layers" in name and self.config.train_expert_only:
                tensor.set_requires_grad(False)
            elif "state_proj" in name and not self.config.train_state_proj:
                tensor.set_requires_grad(False)
            else:
                tensor.set_requires_grad(True)

    def inject_vlm_lora(
        self,
        rank: int = 8,
        alpha: float = 16.0,
        target_modules: Optional[List[str]] = None,
        lora_dropout: float = 0.0,
    ) -> LoraModel:
        """Inject TTML LoRA adapters into VLM text layers while keeping Action Expert trainable."""
        targets = target_modules or [r"vlm_layers\.\d+\.self_attn\.(q_proj|v_proj)$"]
        trainable = [
            "expert_layers",
            "expert_norm",
            "action_in_proj",
            "action_out_proj",
            "action_time_mlp_in",
            "action_time_mlp_out",
        ]
        if self.config.train_state_proj:
            trainable.append("state_proj")
        lora_cfg = LoraConfig(
            rank=rank,
            alpha=alpha,
            target_modules=targets,
            trainable_modules=trainable,
            lora_dropout=lora_dropout,
        )
        return LoraModel(self, lora_cfg)

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    # ------------------------------------------------------------------
    # Weight I/O <-> Unmodified Upstream SmolVLAPolicy
    # ------------------------------------------------------------------

    def load_from_smolvla_policy(self, pt_policy) -> None:
        """Copy all weights from an unmodified upstream ``SmolVLAPolicy`` onto Blackhole."""
        m = pt_policy.model
        vwe = m.vlm_with_expert

        for attr in ("state_proj", "action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out"):
            src = getattr(m, attr)
            dst = getattr(self, attr)
            _set_linear_weights(
                dst,
                src.weight.detach().float().cpu().numpy(),
                src.bias.detach().float().cpu().numpy() if src.bias is not None else None,
            )

        pt_vlm_layers = vwe.get_vlm_model().text_model.layers
        for i, dst_layer in enumerate(self.vlm_layers):
            src_layer = pt_vlm_layers[i]
            _set_norm_weight(dst_layer.input_layernorm, src_layer.input_layernorm.weight.detach().float().cpu().numpy())
            _set_norm_weight(
                dst_layer.post_attention_layernorm,
                src_layer.post_attention_layernorm.weight.detach().float().cpu().numpy(),
            )
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                src_p = getattr(src_layer.self_attn, proj)
                _set_linear_weights(getattr(dst_layer.self_attn, proj), src_p.weight.detach().float().cpu().numpy())
            for proj in ("gate_proj", "up_proj", "down_proj"):
                src_p = getattr(src_layer.mlp, proj)
                _set_linear_weights(getattr(dst_layer.mlp, proj), src_p.weight.detach().float().cpu().numpy())

        pt_exp_layers = vwe.lm_expert.layers
        for i, dst_layer in enumerate(self.expert_layers):
            src_layer = pt_exp_layers[i]
            _set_norm_weight(dst_layer.input_layernorm, src_layer.input_layernorm.weight.detach().float().cpu().numpy())
            _set_norm_weight(
                dst_layer.post_attention_layernorm,
                src_layer.post_attention_layernorm.weight.detach().float().cpu().numpy(),
            )
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                src_p = getattr(src_layer.self_attn, proj)
                _set_linear_weights(getattr(dst_layer.self_attn, proj), src_p.weight.detach().float().cpu().numpy())
            for proj in ("gate_proj", "up_proj", "down_proj"):
                src_p = getattr(src_layer.mlp, proj)
                _set_linear_weights(getattr(dst_layer.mlp, proj), src_p.weight.detach().float().cpu().numpy())

        _set_norm_weight(self.expert_norm, vwe.lm_expert.norm.weight.detach().float().cpu().numpy())

    def export_to_smolvla_policy(self, pt_policy) -> None:
        """Write trained weights (merging any LoRA adapters) back into an upstream ``SmolVLAPolicy``."""
        m = pt_policy.model
        vwe = m.vlm_with_expert

        with torch.no_grad():
            for attr in (
                "state_proj",
                "action_in_proj",
                "action_out_proj",
                "action_time_mlp_in",
                "action_time_mlp_out",
            ):
                dst = getattr(m, attr)
                w, b = _get_linear_weights(getattr(self, attr))
                dst.weight.copy_(torch.from_numpy(w).to(dtype=dst.weight.dtype, device=dst.weight.device))
                if b is not None and dst.bias is not None:
                    dst.bias.copy_(torch.from_numpy(b).to(dtype=dst.bias.dtype, device=dst.bias.device))

            pt_vlm_layers = vwe.get_vlm_model().text_model.layers
            for i, src_layer in enumerate(self.vlm_layers):
                dst_layer = pt_vlm_layers[i]
                dst_layer.input_layernorm.weight.copy_(
                    torch.from_numpy(_get_norm_weight(src_layer.input_layernorm)).to(
                        dtype=dst_layer.input_layernorm.weight.dtype
                    )
                )
                dst_layer.post_attention_layernorm.weight.copy_(
                    torch.from_numpy(_get_norm_weight(src_layer.post_attention_layernorm)).to(
                        dtype=dst_layer.post_attention_layernorm.weight.dtype
                    )
                )
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    dst_p = getattr(dst_layer.self_attn, proj)
                    w, _ = _get_linear_weights(getattr(src_layer.self_attn, proj))
                    dst_p.weight.copy_(torch.from_numpy(w).to(dtype=dst_p.weight.dtype))
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    dst_p = getattr(dst_layer.mlp, proj)
                    w, _ = _get_linear_weights(getattr(src_layer.mlp, proj))
                    dst_p.weight.copy_(torch.from_numpy(w).to(dtype=dst_p.weight.dtype))

            pt_exp_layers = vwe.lm_expert.layers
            for i, src_layer in enumerate(self.expert_layers):
                dst_layer = pt_exp_layers[i]
                dst_layer.input_layernorm.weight.copy_(
                    torch.from_numpy(_get_norm_weight(src_layer.input_layernorm)).to(
                        dtype=dst_layer.input_layernorm.weight.dtype
                    )
                )
                dst_layer.post_attention_layernorm.weight.copy_(
                    torch.from_numpy(_get_norm_weight(src_layer.post_attention_layernorm)).to(
                        dtype=dst_layer.post_attention_layernorm.weight.dtype
                    )
                )
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    dst_p = getattr(dst_layer.self_attn, proj)
                    w, _ = _get_linear_weights(getattr(src_layer.self_attn, proj))
                    dst_p.weight.copy_(torch.from_numpy(w).to(dtype=dst_p.weight.dtype))
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    dst_p = getattr(dst_layer.mlp, proj)
                    w, _ = _get_linear_weights(getattr(src_layer.mlp, proj))
                    dst_p.weight.copy_(torch.from_numpy(w).to(dtype=dst_p.weight.dtype))

            vwe.lm_expert.norm.weight.copy_(
                torch.from_numpy(_get_norm_weight(self.expert_norm)).to(dtype=vwe.lm_expert.norm.weight.dtype)
            )

    # ------------------------------------------------------------------
    # Forward pass (matches VLAFlowMatching.forward exactly)
    # ------------------------------------------------------------------

    def forward(
        self,
        frozen_prefix_embs: ttml.autograd.Tensor,
        state: ttml.autograd.Tensor,
        noisy_actions: ttml.autograd.Tensor,
        time_emb: ttml.autograd.Tensor,
        mask_joint: ttml.autograd.Tensor,
        mask_prefix: ttml.autograd.Tensor,
        mask_cross: ttml.autograd.Tensor,
        cos_joint: ttml.autograd.Tensor,
        sin_joint: ttml.autograd.Tensor,
        cos_prefix: ttml.autograd.Tensor,
        sin_prefix: ttml.autograd.Tensor,
        cos_exp_local: ttml.autograd.Tensor,
        sin_exp_local: ttml.autograd.Tensor,
        prefix_pad_tail: Optional[ttml.autograd.Tensor] = None,
    ) -> ttml.autograd.Tensor:
        """Predict flow velocity ``v_t`` of shape ``[B, 1, chunk_size, max_action_dim]``."""
        cfg = self.config
        H_q = cfg.num_attention_heads
        H_kv = cfg.num_key_value_heads

        # 1. Assemble prefix = [frozen_img_lang_embs, state_proj(state), optional pad_tail]
        state_emb = self.state_proj(state)  # [B, 1, 1, vlm_hidden_size]
        prefix_parts = [frozen_prefix_embs, state_emb]
        if prefix_pad_tail is not None:
            prefix_parts.append(prefix_pad_tail)
        vlm_h = ttml.ops.reshape.concat(prefix_parts, dim=2)  # [B, 1, S_p, 960]
        seq_p = int(vlm_h.shape()[2])

        # 2. Embed suffix = action_time_mlp(concat([action_in_proj(x_t), time_emb]))
        action_emb = self.action_in_proj(noisy_actions)  # [B, 1, chunk_size, 720]
        action_time = ttml.ops.reshape.concat([action_emb, time_emb], dim=-1)  # [B, 1, chunk_size, 1440]
        exp_h = self.action_time_mlp_out(ttml.ops.unary.silu(self.action_time_mlp_in(action_time)))
        seq_s = int(exp_h.shape()[2])

        # 3. 16-layer VLM + Action Expert forward
        multiple_of = cfg.num_vlm_layers // cfg.num_expert_layers
        for layer_idx in range(cfg.num_vlm_layers):
            vlm_layer = self.vlm_layers[layer_idx]
            has_expert = not (multiple_of > 0 and layer_idx > 0 and layer_idx % multiple_of != 0)
            exp_layer = self.expert_layers[layer_idx // multiple_of if multiple_of > 0 else layer_idx] if has_expert else None

            if not self._is_cross_attn_layer(layer_idx):
                # --- Joint self-attention layer ---
                vlm_normed = vlm_layer.input_layernorm(vlm_h)
                q_vlm = ttml.ops.multi_head_utils.split_heads(vlm_layer.self_attn.q_proj(vlm_normed), H_q)
                k_vlm = ttml.ops.multi_head_utils.split_heads(vlm_layer.self_attn.k_proj(vlm_normed), H_kv)
                v_vlm = ttml.ops.multi_head_utils.split_heads(vlm_layer.self_attn.v_proj(vlm_normed), H_kv)

                if exp_layer is not None:
                    exp_normed = exp_layer.input_layernorm(exp_h)
                    q_exp = ttml.ops.multi_head_utils.split_heads(exp_layer.self_attn.q_proj(exp_normed), H_q)
                    k_exp = ttml.ops.multi_head_utils.split_heads(exp_layer.self_attn.k_proj(exp_normed), H_kv)
                    v_exp = ttml.ops.multi_head_utils.split_heads(exp_layer.self_attn.v_proj(exp_normed), H_kv)

                    q_all = apply_hf_rope(ttml.ops.reshape.concat([q_vlm, q_exp], dim=2), cos_joint, sin_joint)
                    k_all = apply_hf_rope(ttml.ops.reshape.concat([k_vlm, k_exp], dim=2), cos_joint, sin_joint)
                    v_all = ttml.ops.reshape.concat([v_vlm, v_exp], dim=2)
                    attn_all = ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q_all, k_all, v_all, mask_joint))

                    attn_vlm = ttml.ops.reshape.slice(attn_all, 2, 0, seq_p)
                    attn_exp = ttml.ops.reshape.slice(attn_all, 2, seq_p, seq_p + seq_s)
                else:
                    q_vlm = apply_hf_rope(q_vlm, cos_prefix, sin_prefix)
                    k_vlm = apply_hf_rope(k_vlm, cos_prefix, sin_prefix)
                    attn_vlm = ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q_vlm, k_vlm, v_vlm, mask_prefix))
                    attn_exp = None
            else:
                # --- Cross-attention layer ---
                vlm_normed = vlm_layer.input_layernorm(vlm_h)
                q_vlm = apply_hf_rope(
                    ttml.ops.multi_head_utils.split_heads(vlm_layer.self_attn.q_proj(vlm_normed), H_q),
                    cos_prefix,
                    sin_prefix,
                )
                k_vlm = apply_hf_rope(
                    ttml.ops.multi_head_utils.split_heads(vlm_layer.self_attn.k_proj(vlm_normed), H_kv),
                    cos_prefix,
                    sin_prefix,
                )
                v_vlm = ttml.ops.multi_head_utils.split_heads(vlm_layer.self_attn.v_proj(vlm_normed), H_kv)
                attn_vlm = ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q_vlm, k_vlm, v_vlm, mask_prefix))

                if exp_layer is not None:
                    exp_normed = exp_layer.input_layernorm(exp_h)
                    q_exp = apply_hf_rope(
                        ttml.ops.multi_head_utils.split_heads(exp_layer.self_attn.q_proj(exp_normed), H_q),
                        cos_exp_local,
                        sin_exp_local,
                    )
                    # Project VLM post-RoPE K and VLM V through expert k_proj / v_proj (NO extra RoPE)
                    k_vlm_flat = ttml.ops.multi_head_utils.heads_fusion(k_vlm)
                    v_vlm_flat = ttml.ops.multi_head_utils.heads_fusion(v_vlm)
                    k_exp = ttml.ops.multi_head_utils.split_heads(exp_layer.self_attn.k_proj(k_vlm_flat), H_kv)
                    v_exp = ttml.ops.multi_head_utils.split_heads(exp_layer.self_attn.v_proj(v_vlm_flat), H_kv)
                    attn_exp = ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q_exp, k_exp, v_exp, mask_cross))
                else:
                    attn_exp = None

            # --- Residual + MLP for VLM (skip last layer's VLM update since VLM output is unused) ---
            if layer_idx < cfg.num_vlm_layers - 1:
                vlm_res = ttml.ops.binary.add(vlm_h, vlm_layer.self_attn.o_proj(attn_vlm))
                vlm_h = ttml.ops.binary.add(vlm_res, vlm_layer.mlp(vlm_layer.post_attention_layernorm(vlm_res)))

            # --- Residual + MLP for Action Expert ---
            if exp_layer is not None and attn_exp is not None:
                exp_res = ttml.ops.binary.add(exp_h, exp_layer.self_attn.o_proj(attn_exp))
                exp_h = ttml.ops.binary.add(exp_res, exp_layer.mlp(exp_layer.post_attention_layernorm(exp_res)))

        # 4. Final norm + action_out_proj
        suffix_out = self.expert_norm(exp_h)
        return self.action_out_proj(suffix_out)

    # ------------------------------------------------------------------
    # Inference: KV-Cached VLM Prefill + Fast Expert Denoise Step
    # ------------------------------------------------------------------

    def compute_vlm_kv_cache(
        self,
        frozen_prefix_embs: ttml.autograd.Tensor,
        state: ttml.autograd.Tensor,
        mask_prefix: ttml.autograd.Tensor,
        cos_prefix: ttml.autograd.Tensor,
        sin_prefix: ttml.autograd.Tensor,
        prefix_pad_tail: Optional[ttml.autograd.Tensor] = None,
    ) -> List[Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]]:
        """Run all 16 SmolVLM text layers once under ``no_grad()`` and return per-layer ``(K_roped, V)``."""
        from ttml.common.utils import no_grad as ttml_no_grad

        cfg = self.config
        H_q = cfg.num_attention_heads
        H_kv = cfg.num_key_value_heads
        kv_list: List[Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]] = []
        with ttml_no_grad():
            state_emb = self.state_proj(state)
            parts = [frozen_prefix_embs, state_emb]
            if prefix_pad_tail is not None:
                parts.append(prefix_pad_tail)
            vlm_h = ttml.ops.reshape.concat(parts, dim=2)
            for layer_idx in range(cfg.num_vlm_layers):
                vlm_layer = self.vlm_layers[layer_idx]
                normed = vlm_layer.input_layernorm(vlm_h)
                q = apply_hf_rope(
                    ttml.ops.multi_head_utils.split_heads(vlm_layer.self_attn.q_proj(normed), H_q),
                    cos_prefix,
                    sin_prefix,
                )
                k = apply_hf_rope(
                    ttml.ops.multi_head_utils.split_heads(vlm_layer.self_attn.k_proj(normed), H_kv),
                    cos_prefix,
                    sin_prefix,
                )
                v = ttml.ops.multi_head_utils.split_heads(vlm_layer.self_attn.v_proj(normed), H_kv)
                kv_list.append((k, v))
                if layer_idx < cfg.num_vlm_layers - 1:
                    attn = ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q, k, v, mask_prefix))
                    res = ttml.ops.binary.add(vlm_h, vlm_layer.self_attn.o_proj(attn))
                    vlm_h = ttml.ops.binary.add(res, vlm_layer.mlp(vlm_layer.post_attention_layernorm(res)))
        return kv_list

    def denoise_step(
        self,
        noisy_actions: ttml.autograd.Tensor,
        time_emb: ttml.autograd.Tensor,
        vlm_kv_cache: List[Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]],
        mask_full: ttml.autograd.Tensor,
        mask_cross: ttml.autograd.Tensor,
        cos_exp: ttml.autograd.Tensor,
        sin_exp: ttml.autograd.Tensor,
        cos_exp_local: ttml.autograd.Tensor,
        sin_exp_local: ttml.autograd.Tensor,
    ) -> ttml.autograd.Tensor:
        """Run one Euler denoising step through the 16-layer Action Expert using cached VLM K/V."""
        from ttml.common.utils import no_grad as ttml_no_grad

        cfg = self.config
        H_q = cfg.num_attention_heads
        H_kv = cfg.num_key_value_heads
        multiple_of = cfg.num_vlm_layers // cfg.num_expert_layers
        with ttml_no_grad():
            action_emb = self.action_in_proj(noisy_actions)
            action_time = ttml.ops.reshape.concat([action_emb, time_emb], dim=-1)
            exp_h = self.action_time_mlp_out(ttml.ops.unary.silu(self.action_time_mlp_in(action_time)))

            for layer_idx in range(cfg.num_vlm_layers):
                has_expert = not (multiple_of > 0 and layer_idx > 0 and layer_idx % multiple_of != 0)
                if not has_expert:
                    continue
                exp_layer = self.expert_layers[layer_idx // multiple_of if multiple_of > 0 else layer_idx]
                k_vlm, v_vlm = vlm_kv_cache[layer_idx]
                exp_normed = exp_layer.input_layernorm(exp_h)

                if not self._is_cross_attn_layer(layer_idx):
                    q_exp = apply_hf_rope(
                        ttml.ops.multi_head_utils.split_heads(exp_layer.self_attn.q_proj(exp_normed), H_q),
                        cos_exp,
                        sin_exp,
                    )
                    k_exp = apply_hf_rope(
                        ttml.ops.multi_head_utils.split_heads(exp_layer.self_attn.k_proj(exp_normed), H_kv),
                        cos_exp,
                        sin_exp,
                    )
                    v_exp = ttml.ops.multi_head_utils.split_heads(exp_layer.self_attn.v_proj(exp_normed), H_kv)
                    k_all = ttml.ops.reshape.concat([k_vlm, k_exp], dim=2)
                    v_all = ttml.ops.reshape.concat([v_vlm, v_exp], dim=2)
                    attn_exp = ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q_exp, k_all, v_all, mask_full))
                else:
                    q_exp = apply_hf_rope(
                        ttml.ops.multi_head_utils.split_heads(exp_layer.self_attn.q_proj(exp_normed), H_q),
                        cos_exp_local,
                        sin_exp_local,
                    )
                    k_vlm_flat = ttml.ops.multi_head_utils.heads_fusion(k_vlm)
                    v_vlm_flat = ttml.ops.multi_head_utils.heads_fusion(v_vlm)
                    k_exp = ttml.ops.multi_head_utils.split_heads(exp_layer.self_attn.k_proj(k_vlm_flat), H_kv)
                    v_exp = ttml.ops.multi_head_utils.split_heads(exp_layer.self_attn.v_proj(v_vlm_flat), H_kv)
                    attn_exp = ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q_exp, k_exp, v_exp, mask_cross))

                exp_res = ttml.ops.binary.add(exp_h, exp_layer.self_attn.o_proj(attn_exp))
                exp_h = ttml.ops.binary.add(exp_res, exp_layer.mlp(exp_layer.post_attention_layernorm(exp_res)))

            suffix_out = self.expert_norm(exp_h)
            return self.action_out_proj(suffix_out)


# ---------------------------------------------------------------------------
# Host-Side Prefix / Flow-Matching Batch Preparation (matches SmolVLAPolicy 1:1)
# ---------------------------------------------------------------------------


def extract_frozen_prefix_inputs(
    pt_policy,
    batch: Dict[str, torch.Tensor],
    noise: Optional[torch.Tensor] = None,
    time: Optional[torch.Tensor] = None,
    dp_mapper=None,
    sample_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Prepare device tensors for one SmolVLA training step using unmodified upstream preprocessing.

    Computes frozen SigLIP image embeddings and frozen token embeddings on CPU under
    ``torch.no_grad()``, constructs exact flow-matching ``(x_t, u_t, time_emb)``, attention
    masks, RoPE cos/sin tables, and valid action loss mask, and uploads them to Blackhole
    (sharded along batch dim 0 when ``dp_mapper`` is supplied for 4-chip DDP).
    """
    from lerobot.policies.common.flow_matching import FlowConvention, make_flow_matching_inputs
    from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding, make_att_2d_masks
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    m = pt_policy.model
    vwe = m.vlm_with_expert
    cfg = pt_policy.config

    with torch.no_grad():
        images, img_masks = pt_policy.prepare_images(batch)
        state = pt_policy.prepare_state(batch).float()  # [B, max_state_dim]
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        actions = pt_policy.prepare_action(batch).float()  # [B, chunk_size, max_action_dim]
        actions_is_pad = batch.get("action_is_pad")

        bsize = actions.shape[0]
        if noise is None:
            noise = m.sample_noise(actions.shape, actions.device)
        if time is None:
            time = m.sample_time(bsize, actions.device)
        x_t, u_t, _ = make_flow_matching_inputs(actions, noise, time, convention=FlowConvention.NOISE_AT_ONE)

        # Frozen image + language prefix embeddings (identical to VLAFlowMatching.embed_prefix)
        embs = []
        pad_masks = []
        att_masks: List[int] = []
        for img, img_mask in zip(images, img_masks, strict=False):
            if m.add_image_special_tokens:
                start_tok = vwe.embed_language_tokens(m.global_image_start_token.to(img.device)).unsqueeze(0).expand(bsize, -1, -1)
                start_mask = torch.ones((bsize, start_tok.shape[1]), dtype=torch.bool)
                embs.append(start_tok.float())
                pad_masks.append(start_mask)
                att_masks += [0] * start_tok.shape[1]

            img_emb = vwe.embed_image(img).float()
            img_emb = img_emb * math.sqrt(img_emb.shape[-1])
            num_img = img_emb.shape[1]
            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img))
            att_masks += [0] * num_img

            if m.add_image_special_tokens:
                end_tok = vwe.embed_language_tokens(m.image_end_token.to(img.device)).unsqueeze(0).expand(bsize, -1, -1)
                end_mask = torch.ones((bsize, end_tok.shape[1]), dtype=torch.bool)
                embs.append(end_tok.float())
                pad_masks.append(end_mask)
                att_masks += [0] * end_tok.shape[1]

        lang_emb = vwe.embed_language_tokens(lang_tokens).float()
        lang_emb = lang_emb * math.sqrt(lang_emb.shape[-1])
        embs.append(lang_emb)
        pad_masks.append(lang_masks.bool())
        att_masks += [0] * lang_emb.shape[1]

        frozen_prefix_np = torch.cat(embs, dim=1).cpu().numpy().astype(np.float32)  # [B, S_img_lang, 960]

        # Account for state token (projected on device!)
        state_mask = torch.ones((bsize, 1), dtype=torch.bool)
        pad_masks.append(state_mask)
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

        suffix_pad_masks = torch.ones((bsize, cfg.chunk_size), dtype=torch.bool)
        suffix_att_masks = torch.ones((bsize, cfg.chunk_size), dtype=torch.bool)

        full_pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        full_att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d_masks = make_att_2d_masks(full_pad_masks, full_att_masks)  # [B, S_p+S_s, S_p+S_s]
        position_ids = (torch.cumsum(full_pad_masks, dim=1) - 1).clamp_min(0)  # [B, S_p+S_s]

        seq_p = prefix_pad_masks.shape[1]
        seq_s = cfg.chunk_size
        pos_joint = position_ids.cpu().numpy()
        pos_prefix = pos_joint[:, :seq_p]
        pos_exp = pos_joint[:, seq_p:]
        pos_exp_local = pos_exp - pos_exp.min(axis=1, keepdims=True)

        mask_joint_bool = att_2d_masks.cpu().numpy()
        mask_prefix_bool = mask_joint_bool[:, :seq_p, :seq_p]
        mask_cross_bool = mask_joint_bool[:, -seq_s:, :seq_p]

        # Sinusoidal timestep embedding [B, chunk_size, expert_hidden_size]
        time_emb = create_sinusoidal_pos_embedding(
            time,
            vwe.expert_hidden_size,
            cfg.min_period,
            cfg.max_period,
            device=torch.device("cpu"),
        ).float()
        time_emb_np = time_emb[:, None, :].expand(bsize, seq_s, vwe.expert_hidden_size).numpy().astype(np.float32)

        # Action loss mask (zero out padded action dims >= action_dim AND action_is_pad)
        action_dim = cfg.action_feature.shape[0] if cfg.action_feature is not None else cfg.max_action_dim
        loss_mask_np = np.zeros((bsize, 1, seq_s, cfg.max_action_dim), dtype=np.float32)
        loss_mask_np[:, :, :, :action_dim] = 1.0
        if actions_is_pad is not None:
            valid_steps = (~actions_is_pad.bool()).cpu().numpy().astype(np.float32)  # [B, seq_s]
            loss_mask_np *= valid_steps[:, None, :, None]

    def _upload(arr: np.ndarray) -> ttml.autograd.Tensor:
        t = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(arr, dtype=np.float32),
            ttnn.Layout.TILE,
            ttnn.DataType.BFLOAT16,
            dp_mapper,
        )
        t.set_requires_grad(False)
        return t

    head_dim = int(vwe.config.text_config.head_dim)
    cos_joint, sin_joint = build_hf_rope_cos_sin(pos_joint, head_dim, 10_000.0, mapper=dp_mapper)
    cos_prefix, sin_prefix = build_hf_rope_cos_sin(pos_prefix, head_dim, 10_000.0, mapper=dp_mapper)
    cos_exp_local, sin_exp_local = build_hf_rope_cos_sin(pos_exp_local, head_dim, 10_000.0, mapper=dp_mapper)

    prefix_pad_tail = None
    if pad_tail_len > 0:
        prefix_pad_tail = _upload(np.zeros((bsize, 1, pad_tail_len, vwe.config.text_config.hidden_size), dtype=np.float32))

    # Per-chip valid_count for masked_mse_loss (under DDP each chip averages its shard equally)
    dp_size = ttml.mesh().axis_size("dp") if (dp_mapper is not None and ttml.maybe_mesh() is not None) else 1
    if sample_weights is not None:
        from tt_lerobot.train.train_utils import apply_sample_weights_to_loss_mask

        loss_mask_np, valid_count_per_shard = apply_sample_weights_to_loss_mask(loss_mask_np, sample_weights, dp_size)
    else:
        valid_count_per_shard = float(loss_mask_np.sum()) / float(dp_size)

    return {
        "frozen_prefix_embs": _upload(frozen_prefix_np[:, None, :, :]),
        "state": _upload(state.cpu().numpy()[:, None, None, :]),
        "noisy_actions": _upload(x_t.cpu().numpy()[:, None, :, :]),
        "target_velocity": _upload(u_t.cpu().numpy()[:, None, :, :]),
        "time_emb": _upload(time_emb_np[:, None, :, :]),
        "mask_joint": make_attention_mask_tensor(mask_joint_bool, mapper=dp_mapper),
        "mask_prefix": make_attention_mask_tensor(mask_prefix_bool, mapper=dp_mapper),
        "mask_cross": make_attention_mask_tensor(mask_cross_bool, mapper=dp_mapper),
        "cos_joint": cos_joint,
        "sin_joint": sin_joint,
        "cos_prefix": cos_prefix,
        "sin_prefix": sin_prefix,
        "cos_exp_local": cos_exp_local,
        "sin_exp_local": sin_exp_local,
        "prefix_pad_tail": prefix_pad_tail,
        "loss_mask": _upload(loss_mask_np),
        "valid_count_per_shard": valid_count_per_shard,
        "noise": noise,
        "time": time,
    }
