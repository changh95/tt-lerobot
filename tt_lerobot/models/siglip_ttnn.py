"""On-device Blackhole ``ttnn`` SigLIP Vision Encoders for SmolVLA and π0.5.

Supports BOTH upstream LeRobot VLA vision backbones on the **same open Blackhole mesh
device** already used by ``ttml`` (via ``ttml.autograd.AutoContext.get_instance().get_device()``)
or any standalone ``ttnn.MeshDevice``:

  1. **SmolVLA SigLIP + 4×4 Pixel-Shuffle Connector** (``SmolVLMVisionTransformer`` +
     ``SmolVLMConnector``):
     ``512×512``, ``patch=16`` (``1024`` patches), ``hidden=768``, ``intermediate=3072``,
     ``heads=12`` (``head_dim=64``), ``depth=12`` -> pixel-shuffle ``[B, 64, 12288]``
     -> ``modality_projection`` ``[B, 64, 960]``.
  2. **π0.5 SigLIP-SO400M + PaliGemma Multimodal Projector** (``SiglipVisionModel`` +
     ``PaliGemmaMultiModalProjector``):
     ``224×224``, ``patch=14`` (``256`` patches), ``hidden=1152``, ``intermediate=4304``
     (zero-padded to tile-aligned ``4320``), ``heads=16`` (``head_dim=72`` zero-padded to
     ``96`` with exact ``scale=1/sqrt(72)``), ``depth=27`` -> ``multi_modal_projector``
     ``[B, 256, 2048]``.

Both ``N=1024`` and ``N=256`` are exact multiples of 32 tiles, so non-causal FlashAttention-2
(``ttnn.transformer.scaled_dot_product_attention(..., is_causal=False)``) runs with ZERO
sequence padding and full BF16 + HiFi4 precision (PCC >= 0.999 vs PyTorch FP32).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import ttnn


def _pad_to_32(x: int) -> int:
    return ((x + 31) // 32) * 32


def _num_mesh_devices(device) -> int:
    if hasattr(device, "get_num_devices"):
        return int(device.get_num_devices())
    return 1


def _to_tt_bf16(
    t: torch.Tensor,
    device,
    *,
    layout=ttnn.TILE_LAYOUT,
) -> ttnn.Tensor:
    kwargs = {}
    if _num_mesh_devices(device) > 1:
        kwargs["mesh_mapper"] = ttnn.ReplicateTensorToMesh(device)
    return ttnn.from_torch(
        t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        **kwargs,
    )


def _gelu_tanh_ttnn(x: ttnn.Tensor) -> ttnn.Tensor:
    """Accurate SFPU GELU on Blackhole (matches HF ``gelu_pytorch_tanh`` to PCC >= 0.9997)."""
    return ttnn.gelu(x, fast_and_approximate_mode=False)


@dataclass
class SigLIPTTNNConfig:
    image_size: int
    patch_size: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    num_layers: int
    layer_norm_eps: float = 1e-6
    hidden_act: str = "gelu_pytorch_tanh"
    # Optional projector metadata
    projector_type: str = "none"  # "smolvlm_connector" | "paligemma_linear" | "none"
    scale_factor: int = 1
    out_hidden_size: int = 0

    @property
    def num_patches_per_side(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.num_patches_per_side ** 2

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def padded_head_dim(self) -> int:
        return _pad_to_32(self.head_dim)

    @property
    def padded_intermediate_size(self) -> int:
        return _pad_to_32(self.intermediate_size)


class _SigLIPEncoderLayerTTNN:
    """Single Blackhole ``ttnn`` SigLIP encoder block (Pre-LN + non-causal MHA + Pre-LN + GELU MLP)."""

    def __init__(self, pt_layer: torch.nn.Module, cfg: SigLIPTTNNConfig, device, compute_cfg) -> None:
        self.cfg = cfg
        self.device = device
        self.compute_cfg = compute_cfg
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.head_dim
        self.padded_head_dim = cfg.padded_head_dim
        self.qkv_dim = self.num_heads * self.padded_head_dim
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        # LayerNorm 1 & 2 weights/biases ([1, 1, 1, H] or [H])
        self.ln1_w = _to_tt_bf16(pt_layer.layer_norm1.weight, device)
        self.ln1_b = _to_tt_bf16(pt_layer.layer_norm1.bias, device)
        self.ln2_w = _to_tt_bf16(pt_layer.layer_norm2.weight, device)
        self.ln2_b = _to_tt_bf16(pt_layer.layer_norm2.bias, device)

        # Fused QKV projection with zero-padded per-head dimension when head_dim % 32 != 0 (e.g. 72 -> 96)
        attn = pt_layer.self_attn
        q_w, q_b = self._pad_head_proj(attn.q_proj.weight, attn.q_proj.bias, is_out=False)
        k_w, k_b = self._pad_head_proj(attn.k_proj.weight, attn.k_proj.bias, is_out=False)
        v_w, v_b = self._pad_head_proj(attn.v_proj.weight, attn.v_proj.bias, is_out=False)
        # Concatenate along output dim: [3 * qkv_dim, H] -> transpose for ttnn.linear -> [H, 3 * qkv_dim]
        qkv_w = torch.cat([q_w, k_w, v_w], dim=0).transpose(0, 1).contiguous()
        qkv_b = torch.cat([q_b, k_b, v_b], dim=0).contiguous()
        self.qkv_w = _to_tt_bf16(qkv_w, device)
        self.qkv_b = _to_tt_bf16(qkv_b, device)

        # Output projection [qkv_dim, H] (padded on input dim if head_dim != padded_head_dim)
        o_w, o_b = self._pad_head_proj(attn.out_proj.weight, attn.out_proj.bias, is_out=True)
        self.o_w = _to_tt_bf16(o_w.transpose(0, 1).contiguous(), device)
        self.o_b = _to_tt_bf16(o_b.contiguous(), device)

        # MLP fc1 [H, I_pad] & fc2 [I_pad, H] (zero-padding I -> I_pad preserves exact GELU(0)=0 math)
        mlp = pt_layer.mlp
        i_orig = cfg.intermediate_size
        i_pad = cfg.padded_intermediate_size
        fc1_w = mlp.fc1.weight.detach().float()  # [I, H]
        fc1_b = mlp.fc1.bias.detach().float()  # [I]
        fc2_w = mlp.fc2.weight.detach().float()  # [H, I]
        fc2_b = mlp.fc2.bias.detach().float()  # [H]
        if i_pad > i_orig:
            pad_n = i_pad - i_orig
            fc1_w = torch.nn.functional.pad(fc1_w, (0, 0, 0, pad_n))
            fc1_b = torch.nn.functional.pad(fc1_b, (0, pad_n))
            fc2_w = torch.nn.functional.pad(fc2_w, (0, pad_n))
        self.fc1_w = _to_tt_bf16(fc1_w.transpose(0, 1).contiguous(), device)
        self.fc1_b = _to_tt_bf16(fc1_b.contiguous(), device)
        self.fc2_w = _to_tt_bf16(fc2_w.transpose(0, 1).contiguous(), device)
        self.fc2_b = _to_tt_bf16(fc2_b.contiguous(), device)

    def _pad_head_proj(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor,
        *,
        is_out: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        w = weight.detach().float()
        b = bias.detach().float()
        if self.padded_head_dim == self.head_dim:
            return w, b
        pad = self.padded_head_dim - self.head_dim
        if not is_out:
            # weight: [num_heads * head_dim, H], bias: [num_heads * head_dim]
            w = w.view(self.num_heads, self.head_dim, -1)
            w = torch.nn.functional.pad(w, (0, 0, 0, pad)).reshape(self.qkv_dim, -1)
            b = b.view(self.num_heads, self.head_dim)
            b = torch.nn.functional.pad(b, (0, pad)).reshape(self.qkv_dim)
            return w, b
        # is_out: weight [H, num_heads * head_dim], bias [H]
        w = w.view(-1, self.num_heads, self.head_dim)
        w = torch.nn.functional.pad(w, (0, pad)).reshape(-1, self.qkv_dim)
        return w, b

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """Forward ``x`` of shape ``[B, 1, S, H]`` -> ``[B, 1, S, H]``."""
        # 1. Pre-LN + Fused QKV
        h = ttnn.layer_norm(
            x,
            weight=self.ln1_w,
            bias=self.ln1_b,
            epsilon=self.cfg.layer_norm_eps,
            compute_kernel_config=self.compute_cfg,
        )
        qkv = ttnn.linear(
            h,
            self.qkv_w,
            bias=self.qkv_b,
            compute_kernel_config=self.compute_cfg,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(h)

        # Split heads: [B, 1, S, 3 * nH * D_pad] -> Q, K, V each [B, nH, S, D_pad]
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv,
            num_heads=self.num_heads,
            num_kv_heads=self.num_heads,
            transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(qkv)

        # Non-causal FlashAttention-2 with exact scale=1/sqrt(head_dim)
        attn_out = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=False,
            scale=self.scale,
            compute_kernel_config=self.compute_cfg,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        ttnn.deallocate(v)

        # Concat heads: [B, nH, S, D_pad] -> [B, 1, S, nH * D_pad]
        concat = ttnn.experimental.nlp_concat_heads(attn_out, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(attn_out)

        proj = ttnn.linear(
            concat,
            self.o_w,
            bias=self.o_b,
            compute_kernel_config=self.compute_cfg,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(concat)

        x1 = ttnn.add(x, proj, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(proj)
        ttnn.deallocate(x)

        # 2. Pre-LN + MLP
        h2 = ttnn.layer_norm(
            x1,
            weight=self.ln2_w,
            bias=self.ln2_b,
            epsilon=self.cfg.layer_norm_eps,
            compute_kernel_config=self.compute_cfg,
        )
        fc1 = ttnn.linear(
            h2,
            self.fc1_w,
            bias=self.fc1_b,
            compute_kernel_config=self.compute_cfg,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(h2)

        act = _gelu_tanh_ttnn(fc1)
        ttnn.deallocate(fc1)

        fc2 = ttnn.linear(
            act,
            self.fc2_w,
            bias=self.fc2_b,
            compute_kernel_config=self.compute_cfg,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(act)

        out = ttnn.add(x1, fc2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(fc2)
        ttnn.deallocate(x1)
        return out

    def deallocate(self) -> None:
        for attr in (
            "ln1_w",
            "ln1_b",
            "ln2_w",
            "ln2_b",
            "qkv_w",
            "qkv_b",
            "o_w",
            "o_b",
            "fc1_w",
            "fc1_b",
            "fc2_w",
            "fc2_b",
        ):
            t = getattr(self, attr, None)
            if t is not None:
                ttnn.deallocate(t)
                setattr(self, attr, None)


class SigLIPVisionTTNN:
    """Complete Blackhole ``ttnn`` SigLIP Vision Encoder (+ optional multimodal projector)."""

    def __init__(
        self,
        pt_vision_model: torch.nn.Module,
        cfg: SigLIPTTNNConfig,
        device,
        *,
        pt_projector: Optional[torch.nn.Module] = None,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.compute_cfg = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

        # Patch embedding Conv2d(3, H, k=P, stride=P) expressed as exact Linear(3*P*P -> H)
        emb = pt_vision_model.embeddings
        conv_w = emb.patch_embedding.weight.detach().float()  # [H, 3, P, P]
        conv_b = emb.patch_embedding.bias.detach().float()  # [H]
        patch_dim = conv_w.shape[1] * conv_w.shape[2] * conv_w.shape[3]
        self.patch_dim = patch_dim
        self.patch_dim_pad = _pad_to_32(patch_dim)
        w_flat = conv_w.reshape(cfg.hidden_size, patch_dim)  # [H, 3*P*P]
        if self.patch_dim_pad > patch_dim:
            w_flat = torch.nn.functional.pad(w_flat, (0, self.patch_dim_pad - patch_dim))
        self.patch_w = _to_tt_bf16(w_flat.transpose(0, 1).contiguous(), device)
        self.patch_b = _to_tt_bf16(conv_b.contiguous(), device)

        # Learned position embedding [1, 1, N_patches, H]
        pos_w = emb.position_embedding.weight.detach().float()
        assert pos_w.shape[0] == cfg.num_patches, (
            f"Expected {cfg.num_patches} pos embeddings, got {pos_w.shape[0]}"
        )
        self.pos_emb = _to_tt_bf16(pos_w.reshape(1, 1, cfg.num_patches, cfg.hidden_size), device)

        # Encoder layers
        self.layers: List[_SigLIPEncoderLayerTTNN] = [
            _SigLIPEncoderLayerTTNN(layer, cfg, device, self.compute_cfg)
            for layer in pt_vision_model.encoder.layers
        ]

        # Post-LayerNorm
        self.post_ln_w = _to_tt_bf16(pt_vision_model.post_layernorm.weight, device)
        self.post_ln_b = _to_tt_bf16(pt_vision_model.post_layernorm.bias, device)

        # Optional multimodal projector
        self.proj_w: Optional[ttnn.Tensor] = None
        self.proj_b: Optional[ttnn.Tensor] = None
        if cfg.projector_type == "smolvlm_connector":
            assert pt_projector is not None
            w = pt_projector.modality_projection.proj.weight.detach().float()  # [out, in]
            self.proj_w = _to_tt_bf16(w.transpose(0, 1).contiguous(), device)
            if pt_projector.modality_projection.proj.bias is not None:
                self.proj_b = _to_tt_bf16(pt_projector.modality_projection.proj.bias.detach().float(), device)
        elif cfg.projector_type == "paligemma_linear":
            assert pt_projector is not None
            w = pt_projector.linear.weight.detach().float()  # [2048, 1152]
            b = pt_projector.linear.bias.detach().float()  # [2048]
            self.proj_w = _to_tt_bf16(w.transpose(0, 1).contiguous(), device)
            self.proj_b = _to_tt_bf16(b.contiguous(), device)

    @classmethod
    def from_smolvla_policy(cls, pt_policy, device=None) -> "SigLIPVisionTTNN":
        if device is None:
            import ttml

            device = ttml.autograd.AutoContext.get_instance().get_device()
        vlm = pt_policy.model.vlm_with_expert.get_vlm_model()
        vis = vlm.vision_model
        vcfg = vis.config
        cfg = SigLIPTTNNConfig(
            image_size=int(vcfg.image_size),
            patch_size=int(vcfg.patch_size),
            hidden_size=int(vcfg.hidden_size),
            intermediate_size=int(vcfg.intermediate_size),
            num_heads=int(vcfg.num_attention_heads),
            num_layers=int(vcfg.num_hidden_layers),
            layer_norm_eps=float(vcfg.layer_norm_eps),
            hidden_act=str(vcfg.hidden_act),
            projector_type="smolvlm_connector",
            scale_factor=int(vlm.connector.scale_factor),
            out_hidden_size=int(vlm.config.text_config.hidden_size),
        )
        return cls(vis, cfg, device, pt_projector=vlm.connector)

    @classmethod
    def from_pi05_policy(cls, pt_policy, device=None) -> "SigLIPVisionTTNN":
        if device is None:
            import ttml

            device = ttml.autograd.AutoContext.get_instance().get_device()
        pg = pt_policy.model.paligemma_with_expert.paligemma.model
        vis = pg.vision_tower.vision_model if hasattr(pg.vision_tower, "vision_model") else pg.vision_tower
        vcfg = vis.config
        cfg = SigLIPTTNNConfig(
            image_size=int(vcfg.image_size),
            patch_size=int(vcfg.patch_size),
            hidden_size=int(vcfg.hidden_size),
            intermediate_size=int(vcfg.intermediate_size),
            num_heads=int(vcfg.num_attention_heads),
            num_layers=int(vcfg.num_hidden_layers),
            layer_norm_eps=float(vcfg.layer_norm_eps),
            hidden_act=str(vcfg.hidden_act),
            projector_type="paligemma_linear",
            scale_factor=1,
            out_hidden_size=int(pg.multi_modal_projector.linear.out_features),
        )
        return cls(vis, cfg, device, pt_projector=pg.multi_modal_projector)

    def _patchify_torch(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Exact non-overlapping patch extraction ``[B, 3, H, W] -> [B, 1, N_patches, patch_dim_pad]``."""
        bsz, ch, h_im, w_im = pixel_values.shape
        p = self.cfg.patch_size
        assert h_im == self.cfg.image_size and w_im == self.cfg.image_size, (
            f"Expected {self.cfg.image_size}x{self.cfg.image_size}, got {h_im}x{w_im}"
        )
        nh = h_im // p
        nw = w_im // p
        # Conv2d(3, D, k=P, s=P) flattens each patch in (C, kH, kW) order
        patches = (
            pixel_values.detach()
            .to(device="cpu", dtype=torch.bfloat16)
            .reshape(bsz, ch, nh, p, nw, p)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(bsz, 1, nh * nw, ch * p * p)
            .contiguous()
        )
        if self.patch_dim_pad > self.patch_dim:
            patches = torch.nn.functional.pad(patches, (0, self.patch_dim_pad - self.patch_dim))
        return patches

    def deallocate(self) -> None:
        """Explicitly release all Blackhole DRAM weight buffers held by this SigLIP instance."""
        for layer in self.layers:
            layer.deallocate()
        for attr in ("patch_w", "patch_b", "pos_emb", "post_ln_w", "post_ln_b", "proj_w", "proj_b"):
            t = getattr(self, attr, None)
            if t is not None:
                ttnn.deallocate(t)
                setattr(self, attr, None)

    @torch.no_grad()
    def forward_ttnn(self, pixel_values: torch.Tensor) -> ttnn.Tensor:
        """Encode ``[B, 3, H, W]`` on 1 or N Blackhole chips (auto data-parallel on multi-chip mesh)."""
        patches_pt = self._patchify_torch(pixel_values)
        n_dev = _num_mesh_devices(self.device)
        from_kwargs = {}
        if n_dev > 1:
            bsz = int(patches_pt.shape[0])
            rem = bsz % n_dev
            if rem != 0:
                pad_b = n_dev - rem
                patches_pt = torch.cat(
                    [patches_pt, torch.zeros((pad_b,) + tuple(patches_pt.shape[1:]), dtype=patches_pt.dtype)],
                    dim=0,
                )
            from_kwargs["mesh_mapper"] = ttnn.ShardTensorToMesh(self.device, dim=0)
        patches_tt = ttnn.from_torch(
            patches_pt,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **from_kwargs,
        )
        x = ttnn.linear(
            patches_tt,
            self.patch_w,
            bias=self.patch_b,
            compute_kernel_config=self.compute_cfg,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(patches_tt)

        x_pos = ttnn.add(x, self.pos_emb, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(x)
        x = x_pos

        for layer in self.layers:
            x = layer.forward(x)

        out = ttnn.layer_norm(
            x,
            weight=self.post_ln_w,
            bias=self.post_ln_b,
            epsilon=self.cfg.layer_norm_eps,
            compute_kernel_config=self.compute_cfg,
        )
        ttnn.deallocate(x)

        if self.cfg.projector_type == "smolvlm_connector":
            local_bsz = int(out.shape[0])
            s = self.cfg.scale_factor
            side = self.cfg.num_patches_per_side
            d = self.cfg.hidden_size
            # Pixel-shuffle on-device in ROW_MAJOR layout matching SmolVLMConnector.pixel_shuffle exactly
            rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(out)
            r1 = ttnn.reshape(rm, (local_bsz, side, side // s, d * s))
            p1 = ttnn.permute(r1, (0, 2, 1, 3))
            ttnn.deallocate(rm)
            r2 = ttnn.reshape(p1, (local_bsz, side // s, side // s, d * s * s))
            p2 = ttnn.permute(r2, (0, 2, 1, 3))
            ttnn.deallocate(p1)
            r3 = ttnn.reshape(p2, (local_bsz, 1, (side // s) * (side // s), d * s * s))
            shuf_tile = ttnn.to_layout(r3, ttnn.TILE_LAYOUT)
            ttnn.deallocate(p2)
            proj = ttnn.linear(
                shuf_tile,
                self.proj_w,
                bias=self.proj_b,
                compute_kernel_config=self.compute_cfg,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ttnn.deallocate(shuf_tile)
            return proj

        if self.cfg.projector_type == "paligemma_linear":
            proj = ttnn.linear(
                out,
                self.proj_w,
                bias=self.proj_b,
                compute_kernel_config=self.compute_cfg,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ttnn.deallocate(out)
            return proj

        return out

    @torch.no_grad()
    def __call__(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Encode ``[B, 3, H, W]`` on Blackhole (1-chip or multi-chip DP) and return ``[B, S_out, D_out]``."""
        orig_bsz = int(pixel_values.shape[0])
        tt_out = self.forward_ttnn(pixel_values)
        n_dev = _num_mesh_devices(self.device)
        if n_dev > 1:
            pt_out = ttnn.to_torch(
                tt_out,
                mesh_composer=ttnn.ConcatMeshToTensor(self.device, dim=0),
            )
        else:
            pt_out = ttnn.to_torch(tt_out)
        ttnn.deallocate(tt_out)
        return pt_out[:orig_bsz].squeeze(1).to(dtype=torch.float32)
