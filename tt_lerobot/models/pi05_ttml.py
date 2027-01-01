"""Full 18-layer π0.5 (PaliGemma-2B + Gemma-300M AdaRMS Action Expert) in TTML for Blackhole.

Matches upstream ``lerobot.policies.pi05.modeling_pi05.PI05Pytorch`` and
``PaliGemmaWithExpertModel`` layer-for-layer with 1:1 HuggingFace safetensors compatibility
(including direct export for unmodified ``PI05Policy`` and ``changh95/tt-pi-0.5``):
  - 18-layer PaliGemma-2B text backbone (width=2048, mlp=16384, GQA 8/1, head_dim=256,
    GemmaRMSNorm, GeGLU) — supports frozen ``no_grad()`` mode, pre-cached VLM K/V mode,
    or ``ttml.modules.LoraModel`` fine-tuning.
  - 18-layer Gemma-300M Action Expert (width=1024, mlp=4096, GQA 8/1, head_dim=256,
    AdaRMSNorm + gated_residual, GeGLU) + final AdaRMSNorm + action_in/out + time_mlp.
  - Native HF half-split RoPE (``apply_hf_rope``, ADR-0005) supporting ``head_dim=256`` with
    zero Q/K weight permutation at load/export time.
  - Supports training-time Real-Time Chunking (``rtc_training_max_delay > 0`` with per-token
    ``adarms_cond`` of shape ``[B, 1, chunk_size, 1024]`` and clean-prefix loss masking).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import ttml
import ttnn
from ttml.common.utils import no_grad as ttml_no_grad
from ttml.modules import AbstractModuleBase, LinearLayer, LoraConfig, LoraLinear, LoraModel, ModuleList

from tt_lerobot.ops.attention import make_attention_mask_tensor, vla_sdpa
from tt_lerobot.ops.mlp import GeGLUMLP
from tt_lerobot.ops.norms import AdaRMSNorm, GemmaRMSNorm, gated_residual
from tt_lerobot.ops.rope import apply_hf_rope, build_hf_rope_cos_sin


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PI05TTMLConfig:
    """Architecture config mirrored from an upstream ``PI05Policy`` instance."""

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
    max_action_dim: int = 32
    chunk_size: int = 50
    min_period: float = 0.004
    max_period: float = 4.0
    train_expert_only: bool = True
    knowledge_insulation: bool = False
    rtc_training_max_delay: int = 0
    include_vlm_layers: bool = True  # Set False when training Expert-only against cached VLM K/V
    runner_type: str = "default"  # "default" | "memory_efficient" (gradient checkpointing)

    @classmethod
    def from_pi05_policy(
        cls,
        policy,
        *,
        train_expert_only: Optional[bool] = None,
        include_vlm_layers: bool = True,
        runner_type: str = "default",
    ) -> "PI05TTMLConfig":
        from lerobot.policies.pi05.modeling_pi05 import get_gemma_config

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
            max_action_dim=int(cfg.max_action_dim),
            chunk_size=int(cfg.chunk_size),
            min_period=float(cfg.min_period),
            max_period=float(cfg.max_period),
            train_expert_only=bool(cfg.train_expert_only if train_expert_only is None else train_expert_only),
            knowledge_insulation=bool(
                getattr(cfg, "knowledge_insulation", False)
                or getattr(policy.model.paligemma_with_expert, "knowledge_insulation", False)
            ),
            rtc_training_max_delay=int(getattr(cfg, "rtc_training_max_delay", 0)),
            include_vlm_layers=include_vlm_layers,
            runner_type=runner_type,
        )


# ---------------------------------------------------------------------------
# Sub-Blocks (PaliGemma-2B Layer & Gemma-300M AdaRMS Expert Layer)
# ---------------------------------------------------------------------------


class _GemmaAttnProjections(AbstractModuleBase):
    def __init__(self, hidden_size: int, q_out: int, kv_out: int) -> None:
        super().__init__()
        self.q_proj = LinearLayer(hidden_size, q_out, has_bias=False)
        self.k_proj = LinearLayer(hidden_size, kv_out, has_bias=False)
        self.v_proj = LinearLayer(hidden_size, kv_out, has_bias=False)
        self.o_proj = LinearLayer(q_out, hidden_size, has_bias=False)


class _PaliGemmaLayer(AbstractModuleBase):
    def __init__(self, width: int, mlp_dim: int, q_out: int, kv_out: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.input_layernorm = GemmaRMSNorm(width, eps=eps)
        self.self_attn = _GemmaAttnProjections(width, q_out, kv_out)
        self.post_attention_layernorm = GemmaRMSNorm(width, eps=eps)
        self.mlp = GeGLUMLP(width, mlp_dim, has_bias=False, gelu_variant=ttnn.GeluVariant.Tanh)


class _GemmaExpertLayer(AbstractModuleBase):
    def __init__(self, width: int, mlp_dim: int, q_out: int, kv_out: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.input_layernorm = AdaRMSNorm(width, cond_dim=width, eps=eps)
        self.self_attn = _GemmaAttnProjections(width, q_out, kv_out)
        self.post_attention_layernorm = AdaRMSNorm(width, cond_dim=width, eps=eps)
        self.mlp = GeGLUMLP(width, mlp_dim, has_bias=False, gelu_variant=ttnn.GeluVariant.Tanh)

    def forward(
        self,
        exp_h: ttml.autograd.Tensor,
        adarms_cond: ttml.autograd.Tensor,
        k_for_action: ttml.autograd.Tensor,
        v_for_action: ttml.autograd.Tensor,
        mask_action: ttml.autograd.Tensor,
        cos_exp: ttml.autograd.Tensor,
        sin_exp: ttml.autograd.Tensor,
        *,
        num_heads: int,
        num_kv_heads: int,
        memory_efficient: bool = False,
    ) -> ttml.autograd.Tensor:
        exp_normed, gate1 = self.input_layernorm(exp_h, adarms_cond)
        q_exp = apply_hf_rope(
            ttml.ops.multi_head_utils.split_heads(self.self_attn.q_proj(exp_normed), num_heads),
            cos_exp,
            sin_exp,
        )
        k_exp = apply_hf_rope(
            ttml.ops.multi_head_utils.split_heads(self.self_attn.k_proj(exp_normed), num_kv_heads),
            cos_exp,
            sin_exp,
        )
        v_exp = ttml.ops.multi_head_utils.split_heads(self.self_attn.v_proj(exp_normed), num_kv_heads)

        k_all = ttml.ops.reshape.concat([k_for_action, k_exp], dim=2)
        v_all = ttml.ops.reshape.concat([v_for_action, v_exp], dim=2)
        attn_exp = ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q_exp, k_all, v_all, mask_action))
        exp_res1 = gated_residual(exp_h, self.self_attn.o_proj(attn_exp), gate1)

        exp_normed2, gate2 = self.post_attention_layernorm(exp_res1, adarms_cond)
        if memory_efficient:
            mlp_out = ttml.models.memory_efficient_runner(
                lambda x, _m: self.mlp(x), exp_normed2, None
            )
        else:
            mlp_out = self.mlp(exp_normed2)
        return gated_residual(exp_res1, mlp_out, gate2)


# ---------------------------------------------------------------------------
# Tensor Upload / Download Helpers (1-chip & Multi-chip Replicated Safe)
# ---------------------------------------------------------------------------


def _upload_param_bf16(tensor: ttml.autograd.Tensor, arr: np.ndarray) -> None:
    dev = ttml.autograd.AutoContext.get_instance().get_device()
    # Explicit copy=True detaches from any file-backed safetensors MAP_PRIVATE mmap
    # (prevents Linux 7.0 + TT-KMD 2.9.0 RO-pin livelock on >2 MiB weight tensors).
    anon = np.array(arr, dtype=np.float32, copy=True, order="C")
    tensor.set_value(
        ttnn.from_torch(
            torch.from_numpy(anon),
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.Layout.TILE,
            device=dev,
        )
    )


def _download_replicated(tensor: ttml.autograd.Tensor) -> np.ndarray:
    m = ttml.maybe_mesh()
    if m is not None and m.num_devices() > 1:
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        composer = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0)
        raw = tensor.to_numpy(ttnn.DataType.FLOAT32, composer=composer)
        shard_len = raw.shape[0] // m.num_devices()
        return raw[:shard_len]
    return tensor.to_numpy(ttnn.DataType.FLOAT32)


def _set_linear(layer: AbstractModuleBase, w_2d: np.ndarray, b_1d: Optional[np.ndarray] = None) -> None:
    out_f, in_f = w_2d.shape
    _upload_param_bf16(layer.weight.tensor, w_2d.reshape(1, 1, out_f, in_f))
    if b_1d is not None and layer.bias is not None:
        _upload_param_bf16(layer.bias.tensor, b_1d.reshape(1, 1, 1, out_f))


def _get_linear(layer: AbstractModuleBase) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    out_f, in_f = layer.out_features, layer.in_features
    w_2d = _download_replicated(layer.weight.tensor).reshape(out_f, in_f)
    if isinstance(layer, LoraLinear):
        rank = int(layer.lora_A.tensor.shape()[-2])
        a = _download_replicated(layer.lora_A.tensor).reshape(rank, in_f)
        b = _download_replicated(layer.lora_B.tensor).reshape(out_f, rank)
        w_2d = w_2d + (b @ a) * float(layer.scaling)
    b_1d = None
    if layer.bias is not None:
        b_1d = _download_replicated(layer.bias.tensor).reshape(out_f)
    return w_2d.astype(np.float32), (b_1d.astype(np.float32) if b_1d is not None else None)


def _set_gemma_norm(norm: GemmaRMSNorm, w_1d: np.ndarray) -> None:
    _upload_param_bf16(norm.weight.tensor, w_1d.reshape(1, 1, 1, norm.dim))


def _get_gemma_norm(norm: GemmaRMSNorm) -> np.ndarray:
    return _download_replicated(norm.weight.tensor).reshape(norm.dim).astype(np.float32)


def _set_adarms_norm(norm: AdaRMSNorm, pt_norm) -> None:
    _set_linear(
        norm.dense,
        pt_norm.dense.weight.detach().float().cpu().numpy(),
        pt_norm.dense.bias.detach().float().cpu().numpy(),
    )


def _get_adarms_norm(norm: AdaRMSNorm, pt_norm) -> None:
    w, b = _get_linear(norm.dense)
    pt_norm.dense.weight.copy_(torch.from_numpy(w).to(dtype=pt_norm.dense.weight.dtype, device=pt_norm.dense.weight.device))
    if b is not None and pt_norm.dense.bias is not None:
        pt_norm.dense.bias.copy_(torch.from_numpy(b).to(dtype=pt_norm.dense.bias.dtype, device=pt_norm.dense.bias.device))


# ---------------------------------------------------------------------------
# Full 18-Layer π0.5 Flow-Matching Model in TTML
# ---------------------------------------------------------------------------


class PI05FlowMatchingTTML(AbstractModuleBase):
    """Full 18-layer π0.5 model (PaliGemma-2B + Gemma-300M AdaRMS Action Expert) in TTML."""

    def __init__(self, config: PI05TTMLConfig) -> None:
        super().__init__()
        self.config = config
        q_out = config.num_heads * config.head_dim  # 2048
        kv_out = config.num_kv_heads * config.head_dim  # 256

        # Action & timestep projections
        self.action_in_proj = LinearLayer(config.max_action_dim, config.expert_width, has_bias=True)
        self.action_out_proj = LinearLayer(config.expert_width, config.max_action_dim, has_bias=True)
        self.time_mlp_in = LinearLayer(config.expert_width, config.expert_width, has_bias=True)
        self.time_mlp_out = LinearLayer(config.expert_width, config.expert_width, has_bias=True)

        # Optional 18-layer PaliGemma-2B text backbone (omitted when training expert-only on cached VLM K/V)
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

        # 18-layer Gemma-300M AdaRMS Action Expert + final AdaRMSNorm
        self.expert_layers = ModuleList(
            [
                _GemmaExpertLayer(
                    width=config.expert_width,
                    mlp_dim=config.expert_mlp_dim,
                    q_out=q_out,
                    kv_out=kv_out,
                    eps=config.rms_norm_eps,
                )
                for _ in range(config.depth)
            ]
        )
        self.expert_norm = AdaRMSNorm(config.expert_width, cond_dim=config.expert_width, eps=config.rms_norm_eps)

        self._vlm_has_trainable = False
        self._fsdp_modules: List[AbstractModuleBase] = []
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

    def unfreeze_vlm(self) -> None:
        """Unfreeze all 18 PaliGemma-2B text layers for full 2.41B+311M VLA fine-tuning (use with FSDP)."""
        for name, tensor in self.parameters().items():
            if "vlm_layers" in name:
                tensor.set_requires_grad(True)
        self._vlm_has_trainable = self.vlm_layers is not None

    def apply_fsdp(
        self,
        *,
        mesh_axis: str = "fsdp",
        reshard_after_forward: bool = True,
        replicate: Tuple[str, ...] = (r"bias$", r"layernorm\.weight$"),
    ) -> int:
        """Apply PyTorch FSDP2-style ``ttml.fsdp.fully_shard`` across single-output submodules.

        Shards PaliGemma-2B MLP + attention projections and Gemma-300M AdaRMS Expert layers
        (weights, gradients, and AdamW moments) across ``mesh_axis`` (4x DRAM reduction on
        QuietBox 2), enabling full 2.41B VLM + 311M Expert unfreezing within 16 GB/chip DRAM.
        Call BEFORE creating ``ttml.optimizers.AdamW``.
        """
        sharded_modules: List[AbstractModuleBase] = []
        if self.vlm_layers is not None:
            for layer in self.vlm_layers:
                for sub in (
                    layer.self_attn.q_proj,
                    layer.self_attn.k_proj,
                    layer.self_attn.v_proj,
                    layer.self_attn.o_proj,
                    layer.mlp,
                ):
                    ttml.fsdp.fully_shard(
                        sub,
                        mesh_axis=mesh_axis,
                        reshard_after_forward=reshard_after_forward,
                        replicate=replicate,
                    )
                    sharded_modules.append(sub)
        for exp_layer in self.expert_layers:
            ttml.fsdp.fully_shard(
                exp_layer,
                mesh_axis=mesh_axis,
                reshard_after_forward=reshard_after_forward,
                replicate=replicate,
            )
            sharded_modules.append(exp_layer)
        self._fsdp_modules = sharded_modules
        return len(sharded_modules)

    def unshard_fsdp(self) -> None:
        """All-gather all FSDP-sharded modules (e.g. before checkpoint export)."""
        for mod in self._fsdp_modules:
            if hasattr(mod, "unshard"):
                mod.unshard()

    def reshard_fsdp(self) -> None:
        """Restore all FSDP-sharded modules back to local 1/N shards."""
        for mod in self._fsdp_modules:
            if hasattr(mod, "reshard"):
                mod.reshard()

    def inject_vlm_lora(
        self,
        rank: int = 8,
        alpha: float = 16.0,
        target_modules: Optional[List[str]] = None,
        lora_dropout: float = 0.0,
    ) -> LoraModel:
        """Inject LoRA adapters into PaliGemma-2B text layers while keeping Gemma-300M Expert trainable."""
        if self.vlm_layers is None:
            raise RuntimeError("Cannot inject VLM LoRA when include_vlm_layers=False")
        targets = target_modules or [r"vlm_layers\.\d+\.self_attn\.(q_proj|v_proj)$"]
        trainable = [
            "expert_layers",
            "expert_norm",
            "action_in_proj",
            "action_out_proj",
            "time_mlp_in",
            "time_mlp_out",
        ]
        lora_cfg = LoraConfig(
            rank=rank,
            alpha=alpha,
            target_modules=targets,
            trainable_modules=trainable,
            lora_dropout=lora_dropout,
        )
        wrapped = LoraModel(self, lora_cfg)
        self._vlm_has_trainable = True
        return wrapped

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    # ------------------------------------------------------------------
    # Weight I/O <-> Unmodified Upstream PI05Policy
    # ------------------------------------------------------------------

    def load_from_pi05_policy(self, pt_policy) -> None:
        """Copy all weights from an unmodified upstream ``PI05Policy`` onto Blackhole."""
        m = pt_policy.model
        pwe = m.paligemma_with_expert

        for attr in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"):
            src = getattr(m, attr)
            _set_linear(
                getattr(self, attr),
                src.weight.detach().float().cpu().numpy(),
                src.bias.detach().float().cpu().numpy() if src.bias is not None else None,
            )

        if self.vlm_layers is not None:
            pt_vlm_layers = pwe.paligemma.model.language_model.layers
            for i, dst_layer in enumerate(self.vlm_layers):
                src_layer = pt_vlm_layers[i]
                _set_gemma_norm(dst_layer.input_layernorm, src_layer.input_layernorm.weight.detach().float().cpu().numpy())
                _set_gemma_norm(
                    dst_layer.post_attention_layernorm,
                    src_layer.post_attention_layernorm.weight.detach().float().cpu().numpy(),
                )
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    _set_linear(
                        getattr(dst_layer.self_attn, proj),
                        getattr(src_layer.self_attn, proj).weight.detach().float().cpu().numpy(),
                    )
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    _set_linear(
                        getattr(dst_layer.mlp, proj),
                        getattr(src_layer.mlp, proj).weight.detach().float().cpu().numpy(),
                    )

        pt_exp_layers = pwe.gemma_expert.model.layers
        for i, dst_layer in enumerate(self.expert_layers):
            src_layer = pt_exp_layers[i]
            _set_adarms_norm(dst_layer.input_layernorm, src_layer.input_layernorm)
            _set_adarms_norm(dst_layer.post_attention_layernorm, src_layer.post_attention_layernorm)
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                _set_linear(
                    getattr(dst_layer.self_attn, proj),
                    getattr(src_layer.self_attn, proj).weight.detach().float().cpu().numpy(),
                )
            for proj in ("gate_proj", "up_proj", "down_proj"):
                _set_linear(
                    getattr(dst_layer.mlp, proj),
                    getattr(src_layer.mlp, proj).weight.detach().float().cpu().numpy(),
                )

        _set_adarms_norm(self.expert_norm, pwe.gemma_expert.model.norm)

    def export_to_pi05_policy(self, pt_policy) -> None:
        """Write trained weights (merging any VLM LoRA adapters, unsharding FSDP if active) back into ``PI05Policy``."""
        m = pt_policy.model
        pwe = m.paligemma_with_expert

        was_fsdp = bool(self._fsdp_modules)
        if was_fsdp:
            self.unshard_fsdp()
        try:
            with torch.no_grad():
                for attr in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"):
                    dst = getattr(m, attr)
                    w, b = _get_linear(getattr(self, attr))
                    dst.weight.copy_(torch.from_numpy(w).to(dtype=dst.weight.dtype, device=dst.weight.device))
                    if b is not None and dst.bias is not None:
                        dst.bias.copy_(torch.from_numpy(b).to(dtype=dst.bias.dtype, device=dst.bias.device))

                if self.vlm_layers is not None:
                    pt_vlm_layers = pwe.paligemma.model.language_model.layers
                    for i, src_layer in enumerate(self.vlm_layers):
                        dst_layer = pt_vlm_layers[i]
                        dst_layer.input_layernorm.weight.copy_(
                            torch.from_numpy(_get_gemma_norm(src_layer.input_layernorm)).to(
                                dtype=dst_layer.input_layernorm.weight.dtype
                            )
                        )
                        dst_layer.post_attention_layernorm.weight.copy_(
                            torch.from_numpy(_get_gemma_norm(src_layer.post_attention_layernorm)).to(
                                dtype=dst_layer.post_attention_layernorm.weight.dtype
                            )
                        )
                        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                            dst_p = getattr(dst_layer.self_attn, proj)
                            w, _ = _get_linear(getattr(src_layer.self_attn, proj))
                            dst_p.weight.copy_(torch.from_numpy(w).to(dtype=dst_p.weight.dtype))
                        for proj in ("gate_proj", "up_proj", "down_proj"):
                            dst_p = getattr(dst_layer.mlp, proj)
                            w, _ = _get_linear(getattr(src_layer.mlp, proj))
                            dst_p.weight.copy_(torch.from_numpy(w).to(dtype=dst_p.weight.dtype))

                pt_exp_layers = pwe.gemma_expert.model.layers
                for i, src_layer in enumerate(self.expert_layers):
                    dst_layer = pt_exp_layers[i]
                    _get_adarms_norm(src_layer.input_layernorm, dst_layer.input_layernorm)
                    _get_adarms_norm(src_layer.post_attention_layernorm, dst_layer.post_attention_layernorm)
                    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                        dst_p = getattr(dst_layer.self_attn, proj)
                        w, _ = _get_linear(getattr(src_layer.self_attn, proj))
                        dst_p.weight.copy_(torch.from_numpy(w).to(dtype=dst_p.weight.dtype))
                    for proj in ("gate_proj", "up_proj", "down_proj"):
                        dst_p = getattr(dst_layer.mlp, proj)
                        w, _ = _get_linear(getattr(src_layer.mlp, proj))
                        dst_p.weight.copy_(torch.from_numpy(w).to(dtype=dst_p.weight.dtype))

                _get_adarms_norm(self.expert_norm, pwe.gemma_expert.model.norm)
        finally:
            if was_fsdp:
                self.reshard_fsdp()

    # ------------------------------------------------------------------
    # Precompute Frozen VLM K/V on Blackhole (zero-grad, 18 tiny [B,1,S_p,256] pairs)
    # ------------------------------------------------------------------

    def compute_vlm_kv_cache(
        self,
        prefix_embs: ttml.autograd.Tensor,
        mask_prefix: ttml.autograd.Tensor,
        cos_prefix: ttml.autograd.Tensor,
        sin_prefix: ttml.autograd.Tensor,
    ) -> List[Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]]:
        """Run all 18 PaliGemma-2B layers under ``no_grad()`` and return per-layer ``(K_roped, V)``."""
        if self.vlm_layers is None:
            raise RuntimeError("vlm_layers not instantiated (include_vlm_layers=False)")
        H_q = self.config.num_heads
        H_kv = self.config.num_kv_heads
        kv_list: List[Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]] = []
        vlm_h = prefix_embs
        with ttml_no_grad():
            for i, vlm_layer in enumerate(self.vlm_layers):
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
                k.set_requires_grad(False)
                v.set_requires_grad(False)
                kv_list.append((k, v))
                if i < self.config.depth - 1:
                    attn = ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q, k, v, mask_prefix))
                    res1 = ttml.ops.binary.add(vlm_h, vlm_layer.self_attn.o_proj(attn))
                    vlm_h = ttml.ops.binary.add(res1, vlm_layer.mlp(vlm_layer.post_attention_layernorm(res1)))
        return kv_list

    # ------------------------------------------------------------------
    # Forward pass (matches PI05Pytorch.forward exactly)
    # ------------------------------------------------------------------

    def forward(
        self,
        noisy_actions: ttml.autograd.Tensor,
        time_emb_sin: ttml.autograd.Tensor,
        mask_action: ttml.autograd.Tensor,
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

        # 1. Suffix embeddings & AdaRMS conditioning
        exp_h = self.action_in_proj(noisy_actions)  # [B, 1, chunk_size, 1024]
        adarms_cond = ttml.ops.unary.silu(
            self.time_mlp_out(ttml.ops.unary.silu(self.time_mlp_in(time_emb_sin)))
        )  # [B, 1, 1 or chunk_size, 1024]

        # 2. Obtain VLM K/V (either precomputed, frozen no_grad, or live autograd for VLM LoRA)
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

        # 3. 18-layer joint forward (VLM prefix stream + Gemma-300M AdaRMS Action Expert)
        mem_eff = cfg.runner_type == "memory_efficient"
        vlm_h = prefix_embs
        for i in range(cfg.depth):
            if live_vlm:
                vlm_layer = self.vlm_layers[i]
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
                if i < cfg.depth - 1:
                    attn_vlm = ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q_vlm, k_vlm, v_vlm, mask_prefix))
                    vlm_res1 = ttml.ops.binary.add(vlm_h, vlm_layer.self_attn.o_proj(attn_vlm))
                    if mem_eff:
                        vlm_mlp_out = ttml.models.memory_efficient_runner(
                            lambda x, _m, _l=vlm_layer: _l.mlp(_l.post_attention_layernorm(x)),
                            vlm_res1,
                            None,
                        )
                    else:
                        vlm_mlp_out = vlm_layer.mlp(vlm_layer.post_attention_layernorm(vlm_res1))
                    vlm_h = ttml.ops.binary.add(vlm_res1, vlm_mlp_out)
                if cfg.knowledge_insulation:
                    k_for_action = ttml.autograd.create_tensor(k_vlm.get_value(), requires_grad=False)
                    v_for_action = ttml.autograd.create_tensor(v_vlm.get_value(), requires_grad=False)
                else:
                    k_for_action, v_for_action = k_vlm, v_vlm
            else:
                k_for_action, v_for_action = vlm_kv_stream[i]

            # Action Expert layer i with AdaRMSNorm + gated_residual (single-output forward for FSDP)
            exp_layer = self.expert_layers[i]
            exp_h = exp_layer(
                exp_h,
                adarms_cond,
                k_for_action,
                v_for_action,
                mask_action,
                cos_exp,
                sin_exp,
                num_heads=H_q,
                num_kv_heads=H_kv,
                memory_efficient=mem_eff,
            )

        # 4. Final AdaRMSNorm + action_out_proj
        suffix_out, _ = self.expert_norm(exp_h, adarms_cond)
        return self.action_out_proj(suffix_out)

    def denoise_step(
        self,
        noisy_actions: ttml.autograd.Tensor,
        time_emb_sin: ttml.autograd.Tensor,
        vlm_kv_cache: List[Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]],
        mask_action: ttml.autograd.Tensor,
        cos_exp: ttml.autograd.Tensor,
        sin_exp: ttml.autograd.Tensor,
        *,
        enable_grad: bool = False,
    ) -> ttml.autograd.Tensor:
        """Run one Euler denoising step through the 18-layer Gemma-300M AdaRMS Expert."""
        from contextlib import nullcontext

        grad_ctx = nullcontext() if enable_grad else ttml_no_grad()
        with grad_ctx:
            return self.forward(
                noisy_actions=noisy_actions,
                time_emb_sin=time_emb_sin,
                mask_action=mask_action,
                cos_exp=cos_exp,
                sin_exp=sin_exp,
                precomputed_vlm_kv=vlm_kv_cache,
            )


# ---------------------------------------------------------------------------
# Host-Side Prefix / Flow-Matching Batch Preparation (matches PI05Policy 1:1)
# ---------------------------------------------------------------------------


def extract_pi05_inputs(
    pt_policy,
    batch: Dict[str, torch.Tensor],
    noise: Optional[torch.Tensor] = None,
    time: Optional[torch.Tensor] = None,
    prefix_mask: Optional[torch.Tensor] = None,
    dp_mapper=None,
    sample_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Prepare Blackhole device tensors for one π0.5 training step via unmodified upstream preprocessing."""
    from lerobot.policies.common.flow_matching import FlowConvention, make_flow_matching_inputs
    from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding, make_att_2d_masks
    from lerobot.policies.pi05.modeling_pi05 import _sample_training_rtc_prefix_mask
    from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    m = pt_policy.model
    cfg = pt_policy.config

    with torch.no_grad():
        images, img_masks = pt_policy._preprocess_images(batch)
        states, state_masks = pt_policy._prepare_memory_states(batch)
        tokens = batch[OBS_LANGUAGE_TOKENS]
        masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        actions = pt_policy.prepare_action(batch).float()
        actions_is_pad = batch.get("action_is_pad")
        bsize = actions.shape[0]

        if noise is None:
            noise = m.sample_noise(actions.shape, actions.device)
        if time is None:
            time = m.sample_time(bsize, actions.device)
        if prefix_mask is None and cfg.rtc_training_max_delay > 0:
            prefix_mask = _sample_training_rtc_prefix_mask(
                bsize, actions.shape[1], cfg.rtc_training_max_delay, actions.device
            )

        x_t, u_t, model_time = make_flow_matching_inputs(
            actions, noise, time, convention=FlowConvention.NOISE_AT_ONE, prefix_mask=prefix_mask
        )

        # Frozen prefix embeddings via upstream SigLIP + PaliGemma embed_language_tokens
        # Honor FineART-VLA causal language marks on target subtask spans when present
        from lerobot.utils.constants import OBS_LANGUAGE_CAUSAL_MARKS

        causal_marks = batch.get(OBS_LANGUAGE_CAUSAL_MARKS)
        had_attr = hasattr(m, "_lang_causal_marks")
        prev_marks = getattr(m, "_lang_causal_marks", None)
        if causal_marks is not None:
            m._lang_causal_marks = causal_marks
        try:
            prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(
                images, img_masks, tokens, masks, states=states, state_masks=state_masks
            )
        finally:
            if causal_marks is not None:
                if had_attr:
                    m._lang_causal_marks = prev_marks
                else:
                    delattr(m, "_lang_causal_marks")
        prefix_embs_np = prefix_embs.float().cpu().numpy().astype(np.float32)  # [B, S_p, 2048]

        seq_p = prefix_pad_masks.shape[1]
        seq_s = cfg.chunk_size
        suffix_pad_masks = torch.ones((bsize, seq_s), dtype=torch.bool)
        suffix_att_list = [1] + [0] * (seq_s - 1)
        suffix_att_masks = torch.tensor(suffix_att_list, dtype=torch.bool)[None, :].expand(bsize, -1)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d = make_att_2d_masks(pad_masks, att_masks).cpu().numpy()  # [B, S_p+S_s, S_p+S_s]
        position_ids = (torch.cumsum(pad_masks, dim=1) - 1).clamp_min(0).cpu().numpy()

        pos_prefix = position_ids[:, :seq_p]
        pos_exp = position_ids[:, seq_p:]
        mask_prefix_bool = att_2d[:, :seq_p, :seq_p]
        mask_action_bool = att_2d[:, seq_p:, :]  # [B, S_s, S_p+S_s]

        # Sinusoidal time embedding: [B, 1, 1024] (standard) or [B, S_s, 1024] (per-token RTC)
        expert_width = m.action_in_proj.out_features
        time_emb_sin = create_sinusoidal_pos_embedding(
            model_time,
            expert_width,
            min_period=cfg.min_period,
            max_period=cfg.max_period,
            device=torch.device("cpu"),
        ).float()
        if time_emb_sin.ndim == 2:
            time_emb_sin_np = time_emb_sin.numpy()[:, None, None, :]  # [B, 1, 1, 1024]
        else:
            time_emb_sin_np = time_emb_sin.numpy()[:, None, :, :]  # [B, 1, S_s, 1024]

        # Loss mask: exclude padded action dims >= action_dim, action_is_pad, AND clean RTC prefix_mask
        original_action_dim = cfg.output_features[ACTION].shape[0]
        loss_mask_np = np.zeros((bsize, 1, seq_s, cfg.max_action_dim), dtype=np.float32)
        loss_mask_np[:, :, :, :original_action_dim] = 1.0

        step_ignore = prefix_mask.bool() if prefix_mask is not None else None
        if actions_is_pad is not None:
            pad_b = torch.as_tensor(actions_is_pad, dtype=torch.bool)
            step_ignore = pad_b if step_ignore is None else (step_ignore | pad_b)
        if step_ignore is not None:
            valid_steps = (~step_ignore).cpu().numpy().astype(np.float32)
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

    head_dim = int(m.paligemma_with_expert.paligemma.model.language_model.config.head_dim)
    cos_prefix, sin_prefix = build_hf_rope_cos_sin(pos_prefix, head_dim, 10_000.0, mapper=dp_mapper)
    cos_exp, sin_exp = build_hf_rope_cos_sin(pos_exp, head_dim, 10_000.0, mapper=dp_mapper)

    dp_size = int(ttml.mesh().shape[1]) if (dp_mapper is not None and ttml.maybe_mesh() is not None) else 1
    if sample_weights is not None:
        from tt_lerobot.train.train_utils import apply_sample_weights_to_loss_mask

        loss_mask_np, valid_count_per_shard = apply_sample_weights_to_loss_mask(loss_mask_np, sample_weights, dp_size)
    else:
        valid_count_per_shard = float(loss_mask_np.sum()) / float(dp_size)

    return {
        "prefix_embs": _upload(prefix_embs_np[:, None, :, :]),
        "noisy_actions": _upload(x_t.numpy()[:, None, :, :]),
        "target_velocity": _upload(u_t.numpy()[:, None, :, :]),
        "time_emb_sin": _upload(time_emb_sin_np),
        "mask_prefix": make_attention_mask_tensor(mask_prefix_bool, mapper=dp_mapper),
        "mask_action": make_attention_mask_tensor(mask_action_bool, mapper=dp_mapper),
        "cos_prefix": cos_prefix,
        "sin_prefix": sin_prefix,
        "cos_exp": cos_exp,
        "sin_exp": sin_exp,
        "loss_mask": _upload(loss_mask_np),
        "valid_count_per_shard": valid_count_per_shard,
        "noise": noise,
        "time": time,
        "prefix_mask": prefix_mask,
    }
