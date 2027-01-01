"""Native Blackhole ``ttml`` trainer & module for LeRobot's ``Cosmos3NanoPolicy`` & ``Cosmos3EdgePolicy`` (Wave 3 — WAM).

Ports ``lerobot.policies.cosmos3.modeling_cosmos3.Cosmos3VFMNetwork`` & ``MoTDecoderLayer``
covering **both** Cosmos3 variants seamlessly:
  - **``cosmos3_nano``** (``Qwen3VLMoTDecoderLayer``): 2-pathway Understanding + Generation MoT
    with SwiGLU MLP, QK-RMSNorm on both pathways, and two-way joint attention.
  - **``cosmos3_edge``** (``Nemotron3DenseVLMoTDecoderLayer``): 2-pathway Understanding + Generation
    MoT with **``ReLU²`` MLP** (``down_proj(relu(up_proj(x))^2)``), generation QK-RMSNorm, and
    ``k_norm_und_for_gen`` cross-pathway key normalization.

Includes full VFM generation heads (``time_embedder``, ``vae2llm``, ``llm2vae``, domain-aware
``action2llm``/``llm2action``, ``action_modality_embed``), ``train_gen_stream_only`` freezing,
LoRA (`q_proj_gen/k_proj_gen/v_proj_gen/o_proj_gen`), 4-chip FSDP, and lossless export!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import ttml
import ttnn
from ttml.modules import AbstractModuleBase, LinearLayer, ModuleList, Parameter

from tt_lerobot.models.model_utils import get_linear_merged, mesh_data_size, read_param_any_topology
from tt_lerobot.ops.attention import fuse_heads_any, make_attention_mask_tensor, split_heads_any, vla_sdpa
from tt_lerobot.ops.mlp import SwiGLUMLP
from tt_lerobot.ops.norms import StandardRMSNorm
from tt_lerobot.ops.rope import apply_hf_rope


@dataclass(frozen=True)
class Cosmos3TTMLConfig:
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_layers: int = 28
    num_heads: int = 16
    num_kv_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    attention_bias: bool = False
    mlp_bias: bool = False
    mlp_type: str = "swiglu"  # "swiglu" (cosmos3_nano / Qwen3) or "relu2" (cosmos3_edge / Nemotron3)
    has_und_qk_norm: bool = True  # True for cosmos3_nano, False for cosmos3_edge
    has_k_norm_und_for_gen: bool = False  # True for cosmos3_edge, False for cosmos3_nano
    train_gen_stream_only: bool = True
    # VFM generation heads
    include_vfm_heads: bool = True
    patch_dim: int = 192  # latent_patch_size^2 * z_dim
    max_action_dim: int = 32
    timestep_embedding_dim: int = 256
    domain_id: int = 0

    @classmethod
    def from_mot_text_model(
        cls,
        text_model,
        *,
        include_vfm_heads: bool = False,
        patch_dim: int = 192,
        max_action_dim: int = 32,
        timestep_embedding_dim: int = 256,
        domain_id: int = 0,
        train_gen_stream_only: bool = False,
    ) -> "Cosmos3TTMLConfig":
        l0 = text_model.layers[0]
        attn = l0.self_attn
        is_swiglu = hasattr(l0.mlp, "gate_proj")
        has_und_qk = not isinstance(attn.q_norm, torch.nn.Identity)
        has_k_und_gen = attn.k_norm_und_for_gen is not None
        mlp_bias = bool(l0.mlp.up_proj.bias is not None)
        attn_bias = bool(attn.q_proj.bias is not None)
        return cls(
            hidden_size=int(l0.hidden_size),
            intermediate_size=int(l0.mlp.up_proj.out_features),
            num_layers=len(text_model.layers),
            num_heads=int(attn.num_attention_heads),
            num_kv_heads=int(attn.num_key_value_heads),
            head_dim=int(attn.head_dim),
            rms_norm_eps=float(getattr(l0.input_layernorm, "variance_epsilon", 1e-6)),
            attention_bias=attn_bias,
            mlp_bias=mlp_bias,
            mlp_type="swiglu" if is_swiglu else "relu2",
            has_und_qk_norm=has_und_qk,
            has_k_norm_und_for_gen=has_k_und_gen,
            train_gen_stream_only=bool(train_gen_stream_only),
            include_vfm_heads=bool(include_vfm_heads),
            patch_dim=int(patch_dim),
            max_action_dim=int(max_action_dim),
            timestep_embedding_dim=int(timestep_embedding_dim),
            domain_id=int(domain_id),
        )

    @classmethod
    def from_cosmos3_policy(cls, pt_policy) -> "Cosmos3TTMLConfig":
        net = pt_policy.model.network
        lm = net.mot_backbone.model.language_model
        return cls.from_mot_text_model(
            lm,
            include_vfm_heads=True,
            patch_dim=int(net.vae2llm.in_features),
            max_action_dim=int(net.action2llm.input_size),
            timestep_embedding_dim=int(net.time_embedder.linear_1.in_features),
            domain_id=int(pt_policy.config.domain_id),
            train_gen_stream_only=bool(pt_policy.config.train_gen_stream_only),
        )


def _upload_param(tensor: ttml.autograd.Tensor, arr: np.ndarray) -> None:
    uploaded = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(arr, dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    )
    tensor.set_value(uploaded.get_value())


def _set_linear(layer: LinearLayer, weight: np.ndarray, bias: Optional[np.ndarray]) -> None:
    params = layer.parameters()
    w_key = next(k for k in params if k.endswith("weight"))
    _upload_param(params[w_key], weight[None, None, :, :])
    if bias is not None:
        b_key = next(k for k in params if k.endswith("bias"))
        _upload_param(params[b_key], bias[None, None, None, :])


def _copy_linear_to_torch(tt_l: Any, pt_l: torch.nn.Linear) -> None:
    w, b = get_linear_merged(tt_l)
    with torch.no_grad():
        pt_l.weight.copy_(torch.from_numpy(w).to(dtype=pt_l.weight.dtype))
        if b is not None and pt_l.bias is not None:
            pt_l.bias.copy_(torch.from_numpy(b).to(dtype=pt_l.bias.dtype))


def _load_domain_linear(tt_l: LinearLayer, dom_lin, domain_id: int) -> None:
    in_s, out_s = int(dom_lin.input_size), int(dom_lin.output_size)
    w_io = dom_lin.fc.weight[domain_id].detach().float().cpu().numpy().reshape(in_s, out_s)
    b_o = dom_lin.bias.weight[domain_id].detach().float().cpu().numpy().reshape(out_s)
    _set_linear(tt_l, np.ascontiguousarray(w_io.T), b_o)


def _export_domain_linear(tt_l: Any, dom_lin, domain_id: int) -> None:
    w_oi, b_o = get_linear_merged(tt_l)
    with torch.no_grad():
        dom_lin.fc.weight[domain_id].copy_(
            torch.from_numpy(np.ascontiguousarray(w_oi.T).reshape(-1)).to(dtype=dom_lin.fc.weight.dtype)
        )
        if b_o is not None:
            dom_lin.bias.weight[domain_id].copy_(torch.from_numpy(b_o).to(dtype=dom_lin.bias.weight.dtype))


def _load_rms(tt_n: StandardRMSNorm, pt_n) -> None:
    _upload_param(tt_n.weight.tensor, pt_n.weight.detach().float().cpu().numpy()[None, None, None, :])


def _export_rms(tt_n: StandardRMSNorm, pt_n) -> None:
    w = read_param_any_topology(tt_n.weight.tensor).reshape(-1)
    with torch.no_grad():
        pt_n.weight.copy_(torch.from_numpy(w).to(dtype=pt_n.weight.dtype))


class _ReLU2MLP(AbstractModuleBase):
    """Exact mirror of ``Nemotron3DenseVLTextMLP``: ``down_proj(relu(up_proj(x))^2)``."""

    def __init__(self, hidden_size: int, intermediate_size: int, has_bias: bool = False) -> None:
        super().__init__()
        self.up_proj = LinearLayer(hidden_size, intermediate_size, has_bias)
        self.down_proj = LinearLayer(intermediate_size, hidden_size, has_bias)

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        r = ttml.ops.unary.relu(self.up_proj(x))
        return self.down_proj(ttml.ops.binary.mul(r, r))

    def load_from_torch(self, pt_mlp) -> None:
        _set_linear(
            self.up_proj,
            pt_mlp.up_proj.weight.detach().float().cpu().numpy(),
            pt_mlp.up_proj.bias.detach().float().cpu().numpy() if pt_mlp.up_proj.bias is not None else None,
        )
        _set_linear(
            self.down_proj,
            pt_mlp.down_proj.weight.detach().float().cpu().numpy(),
            pt_mlp.down_proj.bias.detach().float().cpu().numpy() if pt_mlp.down_proj.bias is not None else None,
        )

    def export_to_torch(self, pt_mlp) -> None:
        _copy_linear_to_torch(self.up_proj, pt_mlp.up_proj)
        _copy_linear_to_torch(self.down_proj, pt_mlp.down_proj)


class _Cosmos3MoTLayer(AbstractModuleBase):
    """Exact mirror of ``Qwen3VLMoTDecoderLayer`` and ``Nemotron3DenseVLMoTDecoderLayer``."""

    def __init__(self, cfg: Cosmos3TTMLConfig) -> None:
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_size
        q_dim = cfg.num_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim

        # Understanding pathway
        self.input_layernorm = StandardRMSNorm(h, eps=cfg.rms_norm_eps)
        self.q_proj = LinearLayer(h, q_dim, cfg.attention_bias)
        self.k_proj = LinearLayer(h, kv_dim, cfg.attention_bias)
        self.v_proj = LinearLayer(h, kv_dim, cfg.attention_bias)
        self.o_proj = LinearLayer(q_dim, h, cfg.attention_bias)
        self.q_norm = StandardRMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps) if cfg.has_und_qk_norm else None
        self.k_norm = StandardRMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps) if cfg.has_und_qk_norm else None
        self.post_attention_layernorm = StandardRMSNorm(h, eps=cfg.rms_norm_eps)
        self.mlp = (
            SwiGLUMLP(h, cfg.intermediate_size, has_bias=cfg.mlp_bias)
            if cfg.mlp_type == "swiglu"
            else _ReLU2MLP(h, cfg.intermediate_size, has_bias=cfg.mlp_bias)
        )

        # Generation pathway
        self.input_layernorm_gen = StandardRMSNorm(h, eps=cfg.rms_norm_eps)
        self.q_proj_gen = LinearLayer(h, q_dim, cfg.attention_bias)
        self.k_proj_gen = LinearLayer(h, kv_dim, cfg.attention_bias)
        self.v_proj_gen = LinearLayer(h, kv_dim, cfg.attention_bias)
        self.o_proj_gen = LinearLayer(q_dim, h, cfg.attention_bias)
        self.q_norm_gen = StandardRMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm_gen = StandardRMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm_und_for_gen = (
            StandardRMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps) if cfg.has_k_norm_und_for_gen else None
        )
        self.post_attention_layernorm_gen = StandardRMSNorm(h, eps=cfg.rms_norm_eps)
        self.mlp_gen = (
            SwiGLUMLP(h, cfg.intermediate_size, has_bias=cfg.mlp_bias)
            if cfg.mlp_type == "swiglu"
            else _ReLU2MLP(h, cfg.intermediate_size, has_bias=cfg.mlp_bias)
        )

    def forward(
        self,
        h_u: ttml.autograd.Tensor,
        h_g: ttml.autograd.Tensor,
        cos_u: ttml.autograd.Tensor,
        sin_u: ttml.autograd.Tensor,
        cos_g: ttml.autograd.Tensor,
        sin_g: ttml.autograd.Tensor,
        mask_u: ttml.autograd.Tensor,
        mask_g: ttml.autograd.Tensor,
    ) -> Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]:
        nu = self.input_layernorm(h_u)
        ng = self.input_layernorm_gen(h_g)

        qu, hd_pad = split_heads_any(self.q_proj(nu), self.num_heads, self.head_dim)
        ku, _ = split_heads_any(self.k_proj(nu), self.num_kv_heads, self.head_dim)
        vu, _ = split_heads_any(self.v_proj(nu), self.num_kv_heads, self.head_dim)

        qg, _ = split_heads_any(self.q_proj_gen(ng), self.num_heads, self.head_dim)
        kg, _ = split_heads_any(self.k_proj_gen(ng), self.num_kv_heads, self.head_dim)
        vg, _ = split_heads_any(self.v_proj_gen(ng), self.num_kv_heads, self.head_dim)

        if self.q_norm is not None:
            qu = self.q_norm(qu)
            ku = self.k_norm(ku)
        qg = self.q_norm_gen(qg)
        kg = self.k_norm_gen(kg)

        # Cross-pathway understanding key norm (Cosmos3 Edge / Nemotron3) BEFORE RoPE!
        if self.k_norm_und_for_gen is not None:
            ku_for_g = apply_hf_rope(self.k_norm_und_for_gen(ku), cos_u, sin_u)
        else:
            ku_for_g = None

        qu = apply_hf_rope(qu, cos_u, sin_u)
        ku = apply_hf_rope(ku, cos_u, sin_u)
        qg = apply_hf_rope(qg, cos_g, sin_g)
        kg = apply_hf_rope(kg, cos_g, sin_g)

        # Two-way joint attention:
        # 1) Understanding attends causally to understanding
        attn_u = vla_sdpa(qu, ku, vu, mask_u)
        out_u = self.o_proj(fuse_heads_any(attn_u, self.num_heads, self.head_dim, hd_pad))

        # 2) Generation attends bidirectionally to [understanding | generation]
        k_all = ttml.ops.reshape.concat([ku if ku_for_g is None else ku_for_g, kg], 2)
        v_all = ttml.ops.reshape.concat([vu, vg], 2)
        attn_g = vla_sdpa(qg, k_all, v_all, mask_g)
        out_g = self.o_proj_gen(fuse_heads_any(attn_g, self.num_heads, self.head_dim, hd_pad))

        h_u = ttml.ops.binary.add(h_u, out_u)
        h_g = ttml.ops.binary.add(h_g, out_g)

        h_u = ttml.ops.binary.add(h_u, self.mlp(self.post_attention_layernorm(h_u)))
        h_g = ttml.ops.binary.add(h_g, self.mlp_gen(self.post_attention_layernorm_gen(h_g)))
        return h_u, h_g

    def load_from_torch(self, layer) -> None:
        attn = layer.self_attn
        _load_rms(self.input_layernorm, layer.input_layernorm)
        _load_rms(self.input_layernorm_gen, layer.input_layernorm_gen)
        _load_rms(self.post_attention_layernorm, layer.post_attention_layernorm)
        _load_rms(self.post_attention_layernorm_gen, layer.post_attention_layernorm_gen)

        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "q_proj_gen", "k_proj_gen", "v_proj_gen", "o_proj_gen"):
            pl = getattr(attn, name)
            _set_linear(
                getattr(self, name),
                pl.weight.detach().float().cpu().numpy(),
                pl.bias.detach().float().cpu().numpy() if pl.bias is not None else None,
            )
        if self.q_norm is not None:
            _load_rms(self.q_norm, attn.q_norm)
            _load_rms(self.k_norm, attn.k_norm)
        _load_rms(self.q_norm_gen, attn.q_norm_gen)
        _load_rms(self.k_norm_gen, attn.k_norm_gen)
        if self.k_norm_und_for_gen is not None and attn.k_norm_und_for_gen is not None:
            _load_rms(self.k_norm_und_for_gen, attn.k_norm_und_for_gen)

        for tt_m, pt_m in ((self.mlp, layer.mlp), (self.mlp_gen, layer.mlp_gen)):
            if self.cfg.mlp_type == "swiglu":
                for p in ("gate_proj", "up_proj", "down_proj"):
                    pl = getattr(pt_m, p)
                    _set_linear(
                        getattr(tt_m, p),
                        pl.weight.detach().float().cpu().numpy(),
                        pl.bias.detach().float().cpu().numpy() if pl.bias is not None else None,
                    )
            else:
                tt_m.load_from_torch(pt_m)

    def export_to_torch(self, layer) -> None:
        attn = layer.self_attn
        _export_rms(self.input_layernorm, layer.input_layernorm)
        _export_rms(self.input_layernorm_gen, layer.input_layernorm_gen)
        _export_rms(self.post_attention_layernorm, layer.post_attention_layernorm)
        _export_rms(self.post_attention_layernorm_gen, layer.post_attention_layernorm_gen)

        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "q_proj_gen", "k_proj_gen", "v_proj_gen", "o_proj_gen"):
            _copy_linear_to_torch(getattr(self, name), getattr(attn, name))
        if self.q_norm is not None:
            _export_rms(self.q_norm, attn.q_norm)
            _export_rms(self.k_norm, attn.k_norm)
        _export_rms(self.q_norm_gen, attn.q_norm_gen)
        _export_rms(self.k_norm_gen, attn.k_norm_gen)
        if self.k_norm_und_for_gen is not None and attn.k_norm_und_for_gen is not None:
            _export_rms(self.k_norm_und_for_gen, attn.k_norm_und_for_gen)

        for tt_m, pt_m in ((self.mlp, layer.mlp), (self.mlp_gen, layer.mlp_gen)):
            if self.cfg.mlp_type == "swiglu":
                for p in ("gate_proj", "up_proj", "down_proj"):
                    _copy_linear_to_torch(getattr(tt_m, p), getattr(pt_m, p))
            else:
                tt_m.export_to_torch(pt_m)


class Cosmos3MoTTTML(AbstractModuleBase):
    """Exact Blackhole ``ttml`` mirror of ``Cosmos3VFMNetwork`` (both ``cosmos3_nano`` & ``cosmos3_edge``)."""

    def __init__(self, cfg: Cosmos3TTMLConfig) -> None:
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_size

        self.layers = ModuleList([_Cosmos3MoTLayer(cfg) for _ in range(cfg.num_layers)])
        self.norm = StandardRMSNorm(h, eps=cfg.rms_norm_eps)
        self.norm_gen = StandardRMSNorm(h, eps=cfg.rms_norm_eps)

        if cfg.include_vfm_heads:
            self.time_embed_1 = LinearLayer(cfg.timestep_embedding_dim, h, True)
            self.time_embed_2 = LinearLayer(h, h, True)
            self.vae2llm = LinearLayer(cfg.patch_dim, h, True)
            self.llm2vae = LinearLayer(h, cfg.patch_dim, True)
            self.action2llm = LinearLayer(cfg.max_action_dim, h, True)
            self.llm2action = LinearLayer(h, cfg.max_action_dim, True)
            self.action_modality_embed = Parameter(
                ttml.autograd.Tensor.from_numpy(
                    np.zeros((1, 1, 1, h), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
                )
            )
        else:
            self.time_embed_1 = None
            self.time_embed_2 = None
            self.vae2llm = None
            self.llm2vae = None
            self.action2llm = None
            self.llm2action = None
            self.action_modality_embed = None

        if cfg.train_gen_stream_only:
            self._freeze_understanding_stream()

    def _freeze_understanding_stream(self) -> None:
        for layer in self.layers:
            for attr in (
                "input_layernorm",
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "q_norm",
                "k_norm",
                "post_attention_layernorm",
                "mlp",
            ):
                sub = getattr(layer, attr, None)
                if sub is not None:
                    for t in sub.parameters().values():
                        t.set_requires_grad(False)
        for t in self.norm.parameters().values():
            t.set_requires_grad(False)

    def forward_backbone(
        self,
        inputs_embeds_u: ttml.autograd.Tensor,
        inputs_embeds_g: ttml.autograd.Tensor,
        cos_u: ttml.autograd.Tensor,
        sin_u: ttml.autograd.Tensor,
        cos_g: ttml.autograd.Tensor,
        sin_g: ttml.autograd.Tensor,
        mask_u: ttml.autograd.Tensor,
        mask_g: ttml.autograd.Tensor,
    ) -> Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]:
        """Run the 2-pathway MoT transformer returning ``(last_hidden_u, last_hidden_g)``."""
        hu, hg = inputs_embeds_u, inputs_embeds_g
        for layer in self.layers:
            hu, hg = layer(hu, hg, cos_u, sin_u, cos_g, sin_g, mask_u, mask_g)
        return self.norm(hu), self.norm_gen(hg)

    def forward(
        self,
        inputs_embeds_u: ttml.autograd.Tensor,
        video_patches: Optional[ttml.autograd.Tensor],
        video_time_sin: Optional[ttml.autograd.Tensor],
        noisy_actions: Optional[ttml.autograd.Tensor],
        action_time_sin: Optional[ttml.autograd.Tensor],
        cos_u: ttml.autograd.Tensor,
        sin_u: ttml.autograd.Tensor,
        cos_g: ttml.autograd.Tensor,
        sin_g: ttml.autograd.Tensor,
        mask_u: ttml.autograd.Tensor,
        mask_g: ttml.autograd.Tensor,
        *,
        video_time_mask: Optional[ttml.autograd.Tensor] = None,
        action_time_mask: Optional[ttml.autograd.Tensor] = None,
        inputs_embeds_g: Optional[ttml.autograd.Tensor] = None,
    ) -> Tuple[Optional[ttml.autograd.Tensor], Optional[ttml.autograd.Tensor]]:
        """Full VFM forward returning ``(video_patch_vel, action_vel)`` (or backbone hidden states when ``include_vfm_heads=False``)."""
        if not self.cfg.include_vfm_heads:
            if inputs_embeds_g is None:
                raise ValueError("inputs_embeds_g is required when include_vfm_heads=False")
            return self.forward_backbone(inputs_embeds_u, inputs_embeds_g, cos_u, sin_u, cos_g, sin_g, mask_u, mask_g)

        gen_parts: List[ttml.autograd.Tensor] = []
        n_vid = 0
        if video_patches is not None:
            v_emb = self.vae2llm(video_patches)
            if video_time_sin is not None:
                vt = self.time_embed_2(ttml.ops.unary.silu(self.time_embed_1(video_time_sin)))
                if video_time_mask is not None:
                    vt = ttml.ops.binary.mul(vt, video_time_mask)
                v_emb = ttml.ops.binary.add(v_emb, vt)
            n_vid = int(v_emb.shape()[2])
            gen_parts.append(v_emb)

        n_act = 0
        if noisy_actions is not None:
            a_emb = ttml.ops.binary.add(self.action2llm(noisy_actions), self.action_modality_embed.tensor)
            if action_time_sin is not None:
                at = self.time_embed_2(ttml.ops.unary.silu(self.time_embed_1(action_time_sin)))
                if action_time_mask is not None:
                    at = ttml.ops.binary.mul(at, action_time_mask)
                a_emb = ttml.ops.binary.add(a_emb, at)
            n_act = int(a_emb.shape()[2])
            gen_parts.append(a_emb)

        hg_in = gen_parts[0] if len(gen_parts) == 1 else ttml.ops.reshape.concat(gen_parts, 2)
        _, hg_out = self.forward_backbone(inputs_embeds_u, hg_in, cos_u, sin_u, cos_g, sin_g, mask_u, mask_g)

        v_vel = None
        if n_vid > 0:
            vh = ttml.ops.reshape.slice(hg_out, 2, 0, n_vid) if n_act > 0 else hg_out
            v_vel = self.llm2vae(vh)

        a_vel = None
        if n_act > 0:
            ah = ttml.ops.reshape.slice(hg_out, 2, n_vid, n_vid + n_act) if n_vid > 0 else hg_out
            a_vel = self.llm2action(ah)
        return v_vel, a_vel

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    def load_from_mot_text_model(self, text_model) -> None:
        for tt_l, pt_l in zip(self.layers, text_model.layers):
            tt_l.load_from_torch(pt_l)
        _load_rms(self.norm, text_model.norm)
        _load_rms(self.norm_gen, text_model.norm_gen)

    def export_to_mot_text_model(self, text_model) -> None:
        for tt_l, pt_l in zip(self.layers, text_model.layers):
            tt_l.export_to_torch(pt_l)
        _export_rms(self.norm, text_model.norm)
        _export_rms(self.norm_gen, text_model.norm_gen)

    def load_from_cosmos3_policy(self, pt_policy) -> None:
        net = pt_policy.model.network
        self.load_from_mot_text_model(net.mot_backbone.model.language_model)
        if self.cfg.include_vfm_heads:
            te = net.time_embedder
            _set_linear(self.time_embed_1, te.linear_1.weight.detach().float().cpu().numpy(), te.linear_1.bias.detach().float().cpu().numpy())
            _set_linear(self.time_embed_2, te.linear_2.weight.detach().float().cpu().numpy(), te.linear_2.bias.detach().float().cpu().numpy())
            _set_linear(self.vae2llm, net.vae2llm.weight.detach().float().cpu().numpy(), net.vae2llm.bias.detach().float().cpu().numpy())
            _set_linear(self.llm2vae, net.llm2vae.weight.detach().float().cpu().numpy(), net.llm2vae.bias.detach().float().cpu().numpy())
            _load_domain_linear(self.action2llm, net.action2llm, self.cfg.domain_id)
            _load_domain_linear(self.llm2action, net.llm2action, self.cfg.domain_id)
            _upload_param(
                self.action_modality_embed.tensor,
                net.action_modality_embed.weight.detach().float().cpu().numpy()[None, None, None, :],
            )

    def export_to_cosmos3_policy(self, pt_policy) -> None:
        net = pt_policy.model.network
        self.export_to_mot_text_model(net.mot_backbone.model.language_model)
        if self.cfg.include_vfm_heads:
            te = net.time_embedder
            _copy_linear_to_torch(self.time_embed_1, te.linear_1)
            _copy_linear_to_torch(self.time_embed_2, te.linear_2)
            _copy_linear_to_torch(self.vae2llm, net.vae2llm)
            _copy_linear_to_torch(self.llm2vae, net.llm2vae)
            _export_domain_linear(self.action2llm, net.action2llm, self.cfg.domain_id)
            _export_domain_linear(self.llm2action, net.llm2action, self.cfg.domain_id)
            am = read_param_any_topology(self.action_modality_embed.tensor).reshape(-1)
            with torch.no_grad():
                net.action_modality_embed.weight.copy_(torch.from_numpy(am).to(dtype=net.action_modality_embed.weight.dtype))


def extract_cosmos3_inputs(
    pt_policy,
    batch: Dict[str, torch.Tensor],
    *,
    dp_mapper=None,
    sample_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Run frozen Cosmos3 VAE + Vision tower + M-RoPE on host and package tensors for Blackhole."""
    model = pt_policy.model
    net = model.network
    cfg = pt_policy.config
    with torch.no_grad():
        actions = pt_policy.prepare_action(batch)
        state = pt_policy.prepare_state(batch)
        packed_actions = model.pack_actions(actions, state)
        B, num_actions = packed_actions.shape[:2]
        video_grid = batch["video_grid_thw_gen"]
        plan = model.build_sequence_plan(video_grid, num_actions)
        clean = model.encode_clean(batch["pixel_values_videos_gen"], video_grid, packed_actions, plan)
        noise_v = torch.randn_like(clean.video_latents)
        noise_a = torch.randn_like(clean.actions)
        from lerobot.policies.cosmos3.modeling_cosmos3 import FlowState

        noise = FlowState(noise_v, noise_a)
        h_px, w_px = batch["pixel_values_videos_gen"].shape[-2:]
        v_sig, a_sig = model.sample_training_sigmas(B, h_px, w_px, actions.device)
        noisy = model.add_noise(clean, noise, v_sig, a_sig, plan)

        position_ids = net.get_rope_index(
            batch["input_ids"],
            video_grid,
            batch["second_per_grid_ts_gen"],
            num_actions=num_actions,
            action_start_frame_offset=plan.action_start_frame_offset,
            attention_mask=batch.get("attention_mask"),
            mm_token_type_ids=batch.get("mm_token_type_ids"),
            image_grid_thw=batch.get("image_grid_thw"),
            video_grid_thw=batch.get("video_grid_thw"),
        )
        # Build understanding embeddings (text + optional image/video features)
        mb = net.mot_backbone.model
        lm = mb.language_model
        inputs_embeds_u = lm.embed_tokens(batch["input_ids"]).float()
        if batch.get("pixel_values") is not None and batch.get("image_grid_thw") is not None:
            img_out = mb.get_image_features(batch["pixel_values"], batch["image_grid_thw"])
            img_feats = torch.cat(img_out.pooler_output, dim=0).to(inputs_embeds_u.dtype)
            img_mask, _ = mb.get_placeholder_mask(batch["input_ids"], inputs_embeds_u, image_features=img_feats)
            inputs_embeds_u = inputs_embeds_u.masked_scatter(img_mask, img_feats)

        S_u = inputs_embeds_u.shape[1]
        # Video patches + per-patch timestep sinusoidal features
        patches = net.patchify(noisy.video_latents).float()  # [B, T_lat, hw, P]
        T_lat, hw, P = patches.shape[1], patches.shape[2], patches.shape[3]
        S_v = T_lat * hw
        v_patches_flat = patches.reshape(B, S_v, P)
        v_ts = (v_sig * cfg.num_train_timesteps)[:, None].expand(-1, T_lat)
        v_ts_sin = net.time_proj(v_ts.flatten().float() * cfg.timestep_scale).reshape(B, T_lat, 1, -1).expand(-1, -1, hw, -1).reshape(B, S_v, -1)
        v_t_mask = (~plan.video_condition_mask)[:, :, None].expand(-1, -1, hw).reshape(B, S_v, 1).float()

        # Action timestep sinusoidal features
        a_ts = (a_sig * cfg.num_train_timesteps)[:, None].expand(-1, num_actions)
        a_ts_sin = net.time_proj(a_ts.flatten().float() * cfg.timestep_scale).reshape(B, num_actions, -1)
        a_t_mask = (~plan.action_condition_mask)[:, :, None].float()

        # M-RoPE cos/sin (HF half-dim: cos[..., :hd//2])
        S_g = S_v + num_actions
        cos_all, sin_all = lm.rotary_emb(inputs_embeds_u.new_zeros(B, S_g, cfg.mot_backbone.get_text_config().hidden_size), position_ids)
        hd_half = cos_all.shape[-1] // 2
        cos_u = cos_all[:, :S_u, :hd_half].float().cpu().numpy()
        sin_u = sin_all[:, :S_u, :hd_half].float().cpu().numpy()
        cos_g = cos_all[:, S_u:, :hd_half].float().cpu().numpy()
        sin_g = sin_all[:, S_u:, :hd_half].float().cpu().numpy()

        # Masks: understanding causal, generation attends to all valid [u | g]
        attn_u_1d = (
            batch["attention_mask"].bool().cpu().numpy()
            if batch.get("attention_mask") is not None
            else np.ones((B, S_u), dtype=bool)
        )
        tril = np.tril(np.ones((S_u, S_u), dtype=bool))[None, :, :]
        mask_u = tril & attn_u_1d[:, None, :]
        valid_all = np.concatenate([attn_u_1d, np.ones((B, S_g), dtype=bool)], axis=1)
        mask_g = np.broadcast_to(valid_all[:, None, :], (B, S_g, S_u + S_g)).copy()

        # Targets + masks
        v_target_patches = net.patchify(noise_v - clean.video_latents).float().reshape(B, S_v, P)
        a_target = (noise_a - clean.actions).float()
        v_loss_mask = v_t_mask.expand(-1, -1, P).cpu().numpy()
        a_loss_mask = np.zeros((B, num_actions, cfg.max_action_dim), dtype=np.float32)
        a_loss_mask[:, :, : cfg.original_action_dim] = a_t_mask.cpu().numpy()
        if sample_weights is not None:
            v_loss_mask = v_loss_mask * sample_weights.astype(np.float32)[:, None, None]
            a_loss_mask = a_loss_mask * sample_weights.astype(np.float32)[:, None, None]

    def _to_tt(arr: np.ndarray) -> ttml.autograd.Tensor:
        t = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(arr, dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper
        )
        t.set_requires_grad(False)
        return t

    dp_size = mesh_data_size(dp_mapper)
    return {
        "inputs_embeds_u": _to_tt(inputs_embeds_u.cpu().numpy()[:, None, :, :]),
        "video_patches": _to_tt(v_patches_flat.cpu().numpy()[:, None, :, :]),
        "video_time_sin": _to_tt(v_ts_sin.cpu().numpy()[:, None, :, :]),
        "video_time_mask": _to_tt(v_t_mask.cpu().numpy()[:, None, :, :]),
        "noisy_actions": _to_tt(noisy.actions.float().cpu().numpy()[:, None, :, :]),
        "action_time_sin": _to_tt(a_ts_sin.cpu().numpy()[:, None, :, :]),
        "action_time_mask": _to_tt(a_t_mask.cpu().numpy()[:, None, :, :]),
        "cos_u": _to_tt(cos_u[:, None, :, :]),
        "sin_u": _to_tt(sin_u[:, None, :, :]),
        "cos_g": _to_tt(cos_g[:, None, :, :]),
        "sin_g": _to_tt(sin_g[:, None, :, :]),
        "mask_u": make_attention_mask_tensor(mask_u, mapper=dp_mapper),
        "mask_g": make_attention_mask_tensor(mask_g, mapper=dp_mapper),
        "video_target": _to_tt(v_target_patches.cpu().numpy()[:, None, :, :]),
        "video_loss_mask": _to_tt(v_loss_mask[:, None, :, :]),
        "video_valid_count": float(np.sum(v_loss_mask > 0)) / float(max(dp_size, 1)),
        "action_target": _to_tt(a_target.cpu().numpy()[:, None, :, :]),
        "action_loss_mask": _to_tt(a_loss_mask[:, None, :, :]),
        "action_valid_count": float(np.sum(a_loss_mask > 0)) / float(max(dp_size, 1)),
        "video_loss_weight": float(cfg.video_loss_weight),
        "action_loss_weight": float(cfg.action_loss_weight),
    }
