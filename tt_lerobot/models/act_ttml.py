"""Native Tenstorrent Blackhole ``ttml`` implementation of LeRobot's ``ACTPolicy`` (Action Chunking Transformer).

Mirrors unmodified upstream ``lerobot.policies.act.modeling_act.ACT`` 1:1:
  - CVAE Encoder (``n_vae_encoder_layers`` BERT-style Transformer layers over ``[CLS, state, actions]``
    with ``action_is_pad`` key-padding mask, reparameterization trick, and exact KL divergence loss)
  - Transformer Encoder (``n_encoder_layers`` over ``[latent, (state), (env_state), (cam_tokens...)]``
    with 1D learnable + 2D sinusoidal positional embeddings added to Q/K)
  - Transformer Decoder (``n_decoder_layers`` DETR-style object queries with self-attention +
    cross-attention to encoder memory + final LayerNorm + ``action_head``)
  - Masked L1 action reconstruction loss (``masked_l1_loss``) + ``kl_weight * mean_kld``
  - Full 1:1 bidirectional weight load/export to unmodified ``ACTPolicy`` (1-chip & 4-chip DDP)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import ttml
import ttnn
from ttml.modules import AbstractModuleBase, LinearLayer, ModuleList, Parameter, RunMode

from tt_lerobot.ops.attention import make_attention_mask_tensor, vla_sdpa
from tt_lerobot.ops.losses import masked_l1_loss


@dataclass
class ACTTTMLConfig:
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    feedforward_activation: str = "relu"
    n_encoder_layers: int = 4
    n_decoder_layers: int = 1
    n_vae_encoder_layers: int = 4
    use_vae: bool = True
    latent_dim: int = 32
    chunk_size: int = 100
    pre_norm: bool = False
    dropout: float = 0.1
    kl_weight: float = 10.0
    state_dim: int = 0
    env_state_dim: int = 0
    action_dim: int = 2
    backbone_dim: int = 512
    num_cameras: int = 1

    @classmethod
    def from_act_policy(cls, pt_policy) -> "ACTTTMLConfig":
        cfg = pt_policy.config
        m = pt_policy.model
        state_dim = int(cfg.robot_state_feature.shape[0]) if cfg.robot_state_feature else 0
        env_state_dim = int(cfg.env_state_feature.shape[0]) if cfg.env_state_feature else 0
        action_dim = int(cfg.action_feature.shape[0])
        num_cameras = len(cfg.image_features) if cfg.image_features else 0
        backbone_dim = int(m.encoder_img_feat_input_proj.in_channels) if num_cameras > 0 else 0
        return cls(
            dim_model=int(cfg.dim_model),
            n_heads=int(cfg.n_heads),
            dim_feedforward=int(cfg.dim_feedforward),
            feedforward_activation=str(cfg.feedforward_activation),
            n_encoder_layers=int(cfg.n_encoder_layers),
            n_decoder_layers=int(cfg.n_decoder_layers),
            n_vae_encoder_layers=int(cfg.n_vae_encoder_layers),
            use_vae=bool(cfg.use_vae),
            latent_dim=int(cfg.latent_dim),
            chunk_size=int(cfg.chunk_size),
            pre_norm=bool(cfg.pre_norm),
            dropout=float(cfg.dropout),
            kl_weight=float(cfg.kl_weight),
            state_dim=state_dim,
            env_state_dim=env_state_dim,
            action_dim=action_dim,
            backbone_dim=backbone_dim,
            num_cameras=num_cameras,
        )


def _upload_param(tensor: ttml.autograd.Tensor, arr: np.ndarray) -> None:
    uploaded = ttml.autograd.Tensor.from_numpy(
        np.array(arr, dtype=np.float32, copy=True, order="C"),
        ttnn.Layout.TILE,
        ttnn.DataType.BFLOAT16,
    )
    tensor.set_value(uploaded.get_value())


def _read_param(tensor: ttml.autograd.Tensor) -> np.ndarray:
    mesh = ttml.maybe_mesh()
    if mesh is not None and mesh.num_devices() > 1:
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        composer = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0)
        full = tensor.to_numpy(ttnn.DataType.FLOAT32, composer=composer)
        n_dev = mesh.num_devices()
        return np.array(full[: full.shape[0] // n_dev], dtype=np.float32, copy=True)
    return np.array(tensor.to_numpy(ttnn.DataType.FLOAT32), dtype=np.float32, copy=True)


def _set_linear(layer: LinearLayer, weight: np.ndarray, bias: Optional[np.ndarray]) -> None:
    params = layer.parameters()
    w_key = next(k for k in params if k.endswith("weight"))
    _upload_param(params[w_key], weight[None, None, :, :])
    if bias is not None:
        b_key = next(k for k in params if k.endswith("bias"))
        _upload_param(params[b_key], bias[None, None, None, :])


def _get_linear(layer: LinearLayer) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    params = layer.parameters()
    w_key = next(k for k in params if k.endswith("weight"))
    w = _read_param(params[w_key])[0, 0]
    b_keys = [k for k in params if k.endswith("bias")]
    b = _read_param(params[b_keys[0]])[0, 0, 0] if b_keys else None
    return w, b


class _LayerNorm(AbstractModuleBase):
    """Standard LayerNorm(x, gamma, beta) matching PyTorch nn.LayerNorm."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = Parameter(
            ttml.autograd.Tensor.from_numpy(
                np.ones((1, 1, 1, dim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
            )
        )
        self.bias = Parameter(
            ttml.autograd.Tensor.from_numpy(
                np.zeros((1, 1, 1, dim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
            )
        )

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        return ttml.ops.layernorm.layernorm(x, self.weight.tensor, self.bias.tensor)

    def load_from_torch(self, ln: torch.nn.LayerNorm) -> None:
        _upload_param(self.weight.tensor, ln.weight.detach().float().cpu().numpy()[None, None, None, :])
        _upload_param(self.bias.tensor, ln.bias.detach().float().cpu().numpy()[None, None, None, :])

    def export_to_torch(self, ln: torch.nn.LayerNorm) -> None:
        w = _read_param(self.weight.tensor)[0, 0, 0]
        b = _read_param(self.bias.tensor)[0, 0, 0]
        with torch.no_grad():
            ln.weight.copy_(torch.from_numpy(w).to(dtype=ln.weight.dtype))
            ln.bias.copy_(torch.from_numpy(b).to(dtype=ln.bias.dtype))


class _MultiheadAttention(AbstractModuleBase):
    """PyTorch nn.MultiheadAttention mirror using separate Q/K/V/O Linears + vla_sdpa."""

    def __init__(self, dim_model: int, n_heads: int) -> None:
        super().__init__()
        self.dim_model = dim_model
        self.n_heads = n_heads
        self.q_proj = LinearLayer(dim_model, dim_model, True)
        self.k_proj = LinearLayer(dim_model, dim_model, True)
        self.v_proj = LinearLayer(dim_model, dim_model, True)
        self.out_proj = LinearLayer(dim_model, dim_model, True)

    def forward(
        self,
        query: ttml.autograd.Tensor,
        key: ttml.autograd.Tensor,
        value: ttml.autograd.Tensor,
        attn_mask: ttml.autograd.Tensor,
    ) -> ttml.autograd.Tensor:
        q = ttml.ops.multi_head_utils.split_heads(self.q_proj(query), self.n_heads)
        k = ttml.ops.multi_head_utils.split_heads(self.k_proj(key), self.n_heads)
        v = ttml.ops.multi_head_utils.split_heads(self.v_proj(value), self.n_heads)
        out = ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q, k, v, attn_mask))
        return self.out_proj(out)

    def load_from_torch(self, mha: torch.nn.MultiheadAttention) -> None:
        in_w = mha.in_proj_weight.detach().float().cpu().numpy()  # [3D, D]
        in_b = mha.in_proj_bias.detach().float().cpu().numpy()  # [3D]
        d = self.dim_model
        _set_linear(self.q_proj, in_w[0:d], in_b[0:d])
        _set_linear(self.k_proj, in_w[d : 2 * d], in_b[d : 2 * d])
        _set_linear(self.v_proj, in_w[2 * d : 3 * d], in_b[2 * d : 3 * d])
        _set_linear(
            self.out_proj,
            mha.out_proj.weight.detach().float().cpu().numpy(),
            mha.out_proj.bias.detach().float().cpu().numpy(),
        )

    def export_to_torch(self, mha: torch.nn.MultiheadAttention) -> None:
        qw, qb = _get_linear(self.q_proj)
        kw, kb = _get_linear(self.k_proj)
        vw, vb = _get_linear(self.v_proj)
        ow, ob = _get_linear(self.out_proj)
        in_w = np.concatenate([qw, kw, vw], axis=0)
        in_b = np.concatenate([qb, kb, vb], axis=0)
        with torch.no_grad():
            mha.in_proj_weight.copy_(torch.from_numpy(in_w).to(dtype=mha.in_proj_weight.dtype))
            mha.in_proj_bias.copy_(torch.from_numpy(in_b).to(dtype=mha.in_proj_bias.dtype))
            mha.out_proj.weight.copy_(torch.from_numpy(ow).to(dtype=mha.out_proj.weight.dtype))
            mha.out_proj.bias.copy_(torch.from_numpy(ob).to(dtype=mha.out_proj.bias.dtype))


def _apply_activation(x: ttml.autograd.Tensor, name: str) -> ttml.autograd.Tensor:
    if name == "relu":
        return ttml.ops.unary.relu(x)
    if name == "gelu":
        return ttml.ops.unary.gelu(x)
    raise ValueError(f"Unsupported ACT activation '{name}' (expected 'relu' or 'gelu')")


class _ACTEncoderLayer(AbstractModuleBase):
    def __init__(self, cfg: ACTTTMLConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.self_attn = _MultiheadAttention(cfg.dim_model, cfg.n_heads)
        self.linear1 = LinearLayer(cfg.dim_model, cfg.dim_feedforward, True)
        self.linear2 = LinearLayer(cfg.dim_feedforward, cfg.dim_model, True)
        self.norm1 = _LayerNorm(cfg.dim_model)
        self.norm2 = _LayerNorm(cfg.dim_model)

    def _drop(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        if self.get_run_mode() == RunMode.TRAIN and self.cfg.dropout > 0.0:
            return ttml.ops.dropout.dropout(x, self.cfg.dropout)
        return x

    def forward(
        self,
        x: ttml.autograd.Tensor,
        pos_embed: Optional[ttml.autograd.Tensor],
        attn_mask: ttml.autograd.Tensor,
    ) -> ttml.autograd.Tensor:
        skip = x
        if self.cfg.pre_norm:
            x = self.norm1(x)
        qk = x if pos_embed is None else ttml.ops.binary.add(x, pos_embed)
        x = self.self_attn(qk, qk, x, attn_mask)
        x = ttml.ops.binary.add(skip, self._drop(x))
        if self.cfg.pre_norm:
            skip = x
            x = self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x
        ff = self.linear2(self._drop(_apply_activation(self.linear1(x), self.cfg.feedforward_activation)))
        x = ttml.ops.binary.add(skip, self._drop(ff))
        if not self.cfg.pre_norm:
            x = self.norm2(x)
        return x

    def load_from_torch(self, layer) -> None:
        self.self_attn.load_from_torch(layer.self_attn)
        _set_linear(self.linear1, layer.linear1.weight.detach().float().cpu().numpy(), layer.linear1.bias.detach().float().cpu().numpy())
        _set_linear(self.linear2, layer.linear2.weight.detach().float().cpu().numpy(), layer.linear2.bias.detach().float().cpu().numpy())
        self.norm1.load_from_torch(layer.norm1)
        self.norm2.load_from_torch(layer.norm2)

    def export_to_torch(self, layer) -> None:
        self.self_attn.export_to_torch(layer.self_attn)
        for tt_l, pt_l in ((self.linear1, layer.linear1), (self.linear2, layer.linear2)):
            w, b = _get_linear(tt_l)
            with torch.no_grad():
                pt_l.weight.copy_(torch.from_numpy(w).to(dtype=pt_l.weight.dtype))
                pt_l.bias.copy_(torch.from_numpy(b).to(dtype=pt_l.bias.dtype))
        self.norm1.export_to_torch(layer.norm1)
        self.norm2.export_to_torch(layer.norm2)


class _ACTDecoderLayer(AbstractModuleBase):
    def __init__(self, cfg: ACTTTMLConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.self_attn = _MultiheadAttention(cfg.dim_model, cfg.n_heads)
        self.multihead_attn = _MultiheadAttention(cfg.dim_model, cfg.n_heads)
        self.linear1 = LinearLayer(cfg.dim_model, cfg.dim_feedforward, True)
        self.linear2 = LinearLayer(cfg.dim_feedforward, cfg.dim_model, True)
        self.norm1 = _LayerNorm(cfg.dim_model)
        self.norm2 = _LayerNorm(cfg.dim_model)
        self.norm3 = _LayerNorm(cfg.dim_model)

    def _drop(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        if self.get_run_mode() == RunMode.TRAIN and self.cfg.dropout > 0.0:
            return ttml.ops.dropout.dropout(x, self.cfg.dropout)
        return x

    def forward(
        self,
        x: ttml.autograd.Tensor,
        encoder_out: ttml.autograd.Tensor,
        decoder_pos_embed: ttml.autograd.Tensor,
        encoder_pos_embed: ttml.autograd.Tensor,
        dec_self_mask: ttml.autograd.Tensor,
        dec_cross_mask: ttml.autograd.Tensor,
    ) -> ttml.autograd.Tensor:
        skip = x
        if self.cfg.pre_norm:
            x = self.norm1(x)
        qk = ttml.ops.binary.add(x, decoder_pos_embed)
        x = self.self_attn(qk, qk, x, dec_self_mask)
        x = ttml.ops.binary.add(skip, self._drop(x))
        if self.cfg.pre_norm:
            skip = x
            x = self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x
        q_cross = ttml.ops.binary.add(x, decoder_pos_embed)
        k_cross = ttml.ops.binary.add(encoder_out, encoder_pos_embed)
        x = self.multihead_attn(q_cross, k_cross, encoder_out, dec_cross_mask)
        x = ttml.ops.binary.add(skip, self._drop(x))
        if self.cfg.pre_norm:
            skip = x
            x = self.norm3(x)
        else:
            x = self.norm2(x)
            skip = x
        ff = self.linear2(self._drop(_apply_activation(self.linear1(x), self.cfg.feedforward_activation)))
        x = ttml.ops.binary.add(skip, self._drop(ff))
        if not self.cfg.pre_norm:
            x = self.norm3(x)
        return x

    def load_from_torch(self, layer) -> None:
        self.self_attn.load_from_torch(layer.self_attn)
        self.multihead_attn.load_from_torch(layer.multihead_attn)
        _set_linear(self.linear1, layer.linear1.weight.detach().float().cpu().numpy(), layer.linear1.bias.detach().float().cpu().numpy())
        _set_linear(self.linear2, layer.linear2.weight.detach().float().cpu().numpy(), layer.linear2.bias.detach().float().cpu().numpy())
        self.norm1.load_from_torch(layer.norm1)
        self.norm2.load_from_torch(layer.norm2)
        self.norm3.load_from_torch(layer.norm3)

    def export_to_torch(self, layer) -> None:
        self.self_attn.export_to_torch(layer.self_attn)
        self.multihead_attn.export_to_torch(layer.multihead_attn)
        for tt_l, pt_l in ((self.linear1, layer.linear1), (self.linear2, layer.linear2)):
            w, b = _get_linear(tt_l)
            with torch.no_grad():
                pt_l.weight.copy_(torch.from_numpy(w).to(dtype=pt_l.weight.dtype))
                pt_l.bias.copy_(torch.from_numpy(b).to(dtype=pt_l.bias.dtype))
        self.norm1.export_to_torch(layer.norm1)
        self.norm2.export_to_torch(layer.norm2)
        self.norm3.export_to_torch(layer.norm3)


class ACTTTML(AbstractModuleBase):
    """Full Action Chunking Transformer (CVAE Encoder + Encoder + Decoder) on Blackhole ``ttml``."""

    def __init__(self, cfg: ACTTTMLConfig) -> None:
        super().__init__()
        self.config = cfg
        d = cfg.dim_model

        # 1. CVAE Encoder
        if cfg.use_vae:
            self.vae_encoder_layers = ModuleList([_ACTEncoderLayer(cfg) for _ in range(cfg.n_vae_encoder_layers)])
            self.vae_encoder_norm = _LayerNorm(d) if cfg.pre_norm else None
            self.vae_encoder_cls_embed = Parameter(
                ttml.autograd.Tensor.from_numpy(np.zeros((1, 1, 1, d), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
            )
            if cfg.state_dim > 0:
                self.vae_encoder_robot_state_input_proj = LinearLayer(cfg.state_dim, d, True)
            self.vae_encoder_action_input_proj = LinearLayer(cfg.action_dim, d, True)
            self.vae_encoder_latent_output_proj = LinearLayer(d, cfg.latent_dim * 2, True)
            # Fixed sinusoidal positional embedding (no grad)
            num_vae_tok = 1 + cfg.chunk_size + (1 if cfg.state_dim > 0 else 0)
            self._vae_pos_enc = ttml.autograd.Tensor.from_numpy(
                np.zeros((1, 1, num_vae_tok, d), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
            )
            self._vae_pos_enc.set_requires_grad(False)

        # 2. Transformer Encoder
        self.encoder_layers = ModuleList([_ACTEncoderLayer(cfg) for _ in range(cfg.n_encoder_layers)])
        self.encoder_norm = _LayerNorm(d) if cfg.pre_norm else None
        self.encoder_latent_input_proj = LinearLayer(cfg.latent_dim, d, True)
        if cfg.state_dim > 0:
            self.encoder_robot_state_input_proj = LinearLayer(cfg.state_dim, d, True)
        if cfg.env_state_dim > 0:
            self.encoder_env_state_input_proj = LinearLayer(cfg.env_state_dim, d, True)
        if cfg.num_cameras > 0:
            self.encoder_img_feat_input_proj = LinearLayer(cfg.backbone_dim, d, True)

        n_1d = 1 + (1 if cfg.state_dim > 0 else 0) + (1 if cfg.env_state_dim > 0 else 0)
        self.encoder_1d_feature_pos_embed = Parameter(
            ttml.autograd.Tensor.from_numpy(np.zeros((1, 1, n_1d, d), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        )

        # 3. Transformer Decoder + Action Head
        self.decoder_layers = ModuleList([_ACTDecoderLayer(cfg) for _ in range(cfg.n_decoder_layers)])
        self.decoder_norm = _LayerNorm(d)
        self.decoder_pos_embed = Parameter(
            ttml.autograd.Tensor.from_numpy(
                np.zeros((1, 1, cfg.chunk_size, d), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
            )
        )
        self.action_head = LinearLayer(d, cfg.action_dim, True)

    def load_from_act_policy(self, pt_policy) -> None:
        m = pt_policy.model
        cfg = self.config
        if cfg.use_vae:
            for tt_l, pt_l in zip(self.vae_encoder_layers, m.vae_encoder.layers, strict=True):
                tt_l.load_from_torch(pt_l)
            if self.vae_encoder_norm is not None:
                self.vae_encoder_norm.load_from_torch(m.vae_encoder.norm)
            _upload_param(
                self.vae_encoder_cls_embed.tensor,
                m.vae_encoder_cls_embed.weight.detach().float().cpu().numpy()[None, None, :, :],
            )
            if cfg.state_dim > 0:
                _set_linear(
                    self.vae_encoder_robot_state_input_proj,
                    m.vae_encoder_robot_state_input_proj.weight.detach().float().cpu().numpy(),
                    m.vae_encoder_robot_state_input_proj.bias.detach().float().cpu().numpy(),
                )
            _set_linear(
                self.vae_encoder_action_input_proj,
                m.vae_encoder_action_input_proj.weight.detach().float().cpu().numpy(),
                m.vae_encoder_action_input_proj.bias.detach().float().cpu().numpy(),
            )
            _set_linear(
                self.vae_encoder_latent_output_proj,
                m.vae_encoder_latent_output_proj.weight.detach().float().cpu().numpy(),
                m.vae_encoder_latent_output_proj.bias.detach().float().cpu().numpy(),
            )
            _upload_param(
                self._vae_pos_enc,
                m.vae_encoder_pos_enc.detach().float().cpu().numpy()[:, None, :, :],
            )

        for tt_l, pt_l in zip(self.encoder_layers, m.encoder.layers, strict=True):
            tt_l.load_from_torch(pt_l)
        if self.encoder_norm is not None:
            self.encoder_norm.load_from_torch(m.encoder.norm)
        _set_linear(
            self.encoder_latent_input_proj,
            m.encoder_latent_input_proj.weight.detach().float().cpu().numpy(),
            m.encoder_latent_input_proj.bias.detach().float().cpu().numpy(),
        )
        if cfg.state_dim > 0:
            _set_linear(
                self.encoder_robot_state_input_proj,
                m.encoder_robot_state_input_proj.weight.detach().float().cpu().numpy(),
                m.encoder_robot_state_input_proj.bias.detach().float().cpu().numpy(),
            )
        if cfg.env_state_dim > 0:
            _set_linear(
                self.encoder_env_state_input_proj,
                m.encoder_env_state_input_proj.weight.detach().float().cpu().numpy(),
                m.encoder_env_state_input_proj.bias.detach().float().cpu().numpy(),
            )
        if cfg.num_cameras > 0:
            conv_w = m.encoder_img_feat_input_proj.weight.detach().float().cpu().numpy()[:, :, 0, 0]
            conv_b = m.encoder_img_feat_input_proj.bias.detach().float().cpu().numpy()
            _set_linear(self.encoder_img_feat_input_proj, conv_w, conv_b)

        _upload_param(
            self.encoder_1d_feature_pos_embed.tensor,
            m.encoder_1d_feature_pos_embed.weight.detach().float().cpu().numpy()[None, None, :, :],
        )

        for tt_l, pt_l in zip(self.decoder_layers, m.decoder.layers, strict=True):
            tt_l.load_from_torch(pt_l)
        self.decoder_norm.load_from_torch(m.decoder.norm)
        _upload_param(
            self.decoder_pos_embed.tensor,
            m.decoder_pos_embed.weight.detach().float().cpu().numpy()[None, None, :, :],
        )
        _set_linear(
            self.action_head,
            m.action_head.weight.detach().float().cpu().numpy(),
            m.action_head.bias.detach().float().cpu().numpy(),
        )

    def export_to_act_policy(self, pt_policy) -> None:
        m = pt_policy.model
        cfg = self.config

        def _copy_lin(tt_l: LinearLayer, pt_l: torch.nn.Linear) -> None:
            w, b = _get_linear(tt_l)
            with torch.no_grad():
                pt_l.weight.copy_(torch.from_numpy(w).to(dtype=pt_l.weight.dtype))
                if b is not None and pt_l.bias is not None:
                    pt_l.bias.copy_(torch.from_numpy(b).to(dtype=pt_l.bias.dtype))

        if cfg.use_vae:
            for tt_l, pt_l in zip(self.vae_encoder_layers, m.vae_encoder.layers, strict=True):
                tt_l.export_to_torch(pt_l)
            if self.vae_encoder_norm is not None:
                self.vae_encoder_norm.export_to_torch(m.vae_encoder.norm)
            with torch.no_grad():
                m.vae_encoder_cls_embed.weight.copy_(
                    torch.from_numpy(_read_param(self.vae_encoder_cls_embed.tensor)[0, 0]).to(
                        dtype=m.vae_encoder_cls_embed.weight.dtype
                    )
                )
            if cfg.state_dim > 0:
                _copy_lin(self.vae_encoder_robot_state_input_proj, m.vae_encoder_robot_state_input_proj)
            _copy_lin(self.vae_encoder_action_input_proj, m.vae_encoder_action_input_proj)
            _copy_lin(self.vae_encoder_latent_output_proj, m.vae_encoder_latent_output_proj)

        for tt_l, pt_l in zip(self.encoder_layers, m.encoder.layers, strict=True):
            tt_l.export_to_torch(pt_l)
        if self.encoder_norm is not None:
            self.encoder_norm.export_to_torch(m.encoder.norm)
        _copy_lin(self.encoder_latent_input_proj, m.encoder_latent_input_proj)
        if cfg.state_dim > 0:
            _copy_lin(self.encoder_robot_state_input_proj, m.encoder_robot_state_input_proj)
        if cfg.env_state_dim > 0:
            _copy_lin(self.encoder_env_state_input_proj, m.encoder_env_state_input_proj)
        if cfg.num_cameras > 0:
            w, b = _get_linear(self.encoder_img_feat_input_proj)
            with torch.no_grad():
                m.encoder_img_feat_input_proj.weight.copy_(
                    torch.from_numpy(w[:, :, None, None]).to(dtype=m.encoder_img_feat_input_proj.weight.dtype)
                )
                m.encoder_img_feat_input_proj.bias.copy_(
                    torch.from_numpy(b).to(dtype=m.encoder_img_feat_input_proj.bias.dtype)
                )
        with torch.no_grad():
            m.encoder_1d_feature_pos_embed.weight.copy_(
                torch.from_numpy(_read_param(self.encoder_1d_feature_pos_embed.tensor)[0, 0]).to(
                    dtype=m.encoder_1d_feature_pos_embed.weight.dtype
                )
            )
            m.decoder_pos_embed.weight.copy_(
                torch.from_numpy(_read_param(self.decoder_pos_embed.tensor)[0, 0]).to(
                    dtype=m.decoder_pos_embed.weight.dtype
                )
            )

        for tt_l, pt_l in zip(self.decoder_layers, m.decoder.layers, strict=True):
            tt_l.export_to_torch(pt_l)
        self.decoder_norm.export_to_torch(m.decoder.norm)
        _copy_lin(self.action_head, m.action_head)

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    def forward(
        self,
        *,
        state: Optional[ttml.autograd.Tensor],
        env_state: Optional[ttml.autograd.Tensor],
        cam_features: Optional[ttml.autograd.Tensor],
        cam_pos_embed: Optional[ttml.autograd.Tensor],
        decoder_zeros: ttml.autograd.Tensor,
        enc_mask: ttml.autograd.Tensor,
        dec_self_mask: ttml.autograd.Tensor,
        dec_cross_mask: ttml.autograd.Tensor,
        actions: Optional[ttml.autograd.Tensor] = None,
        vae_mask: Optional[ttml.autograd.Tensor] = None,
        latent_eps: Optional[ttml.autograd.Tensor] = None,
        zero_latent: Optional[ttml.autograd.Tensor] = None,
    ) -> Tuple[ttml.autograd.Tensor, Optional[ttml.autograd.Tensor], Optional[ttml.autograd.Tensor]]:
        """Forward pass returning ``(actions_hat [B,1,chunk,A], mu [B,1,1,L]|None, log_sigma_x2|None)``."""
        cfg = self.config
        b_local = int(decoder_zeros.shape()[0])

        mu = None
        log_sigma_x2 = None
        if cfg.use_vae and actions is not None and self.get_run_mode() == RunMode.TRAIN:
            assert vae_mask is not None and latent_eps is not None
            cls_b = ttml.ops.unary.broadcast_batch(self.vae_encoder_cls_embed.tensor, b_local)
            parts = [cls_b]
            if cfg.state_dim > 0:
                assert state is not None
                parts.append(self.vae_encoder_robot_state_input_proj(state))
            parts.append(self.vae_encoder_action_input_proj(actions))
            vae_x = ttml.ops.reshape.concat(parts, 2)
            for layer in self.vae_encoder_layers:
                vae_x = layer(vae_x, self._vae_pos_enc, vae_mask)
            if self.vae_encoder_norm is not None:
                vae_x = self.vae_encoder_norm(vae_x)
            cls_out = ttml.ops.reshape.slice(vae_x, 2, 0, 1)  # [B, 1, 1, D]
            pdf = self.vae_encoder_latent_output_proj(cls_out)  # [B, 1, 1, 2L]
            mu = ttml.ops.reshape.slice(pdf, 3, 0, cfg.latent_dim)
            log_sigma_x2 = ttml.ops.reshape.slice(pdf, 3, cfg.latent_dim, cfg.latent_dim * 2)
            std = ttml.ops.unary.exp(ttml.ops.binary.mul(log_sigma_x2, 0.5))
            latent_sample = ttml.ops.binary.add(mu, ttml.ops.binary.mul(std, latent_eps))
        else:
            assert zero_latent is not None
            latent_sample = zero_latent

        # Transformer Encoder tokens: [latent, (state), (env_state), (cam_tokens)]
        enc_parts = [self.encoder_latent_input_proj(latent_sample)]
        if cfg.state_dim > 0:
            assert state is not None
            enc_parts.append(self.encoder_robot_state_input_proj(state))
        if cfg.env_state_dim > 0:
            assert env_state is not None
            enc_parts.append(self.encoder_env_state_input_proj(env_state))
        if cfg.num_cameras > 0:
            assert cam_features is not None and cam_pos_embed is not None
            enc_parts.append(self.encoder_img_feat_input_proj(cam_features))
            enc_pos = ttml.ops.reshape.concat([self.encoder_1d_feature_pos_embed.tensor, cam_pos_embed], 2)
        else:
            enc_pos = self.encoder_1d_feature_pos_embed.tensor

        enc_x = ttml.ops.reshape.concat(enc_parts, 2)
        for layer in self.encoder_layers:
            enc_x = layer(enc_x, enc_pos, enc_mask)
        if self.encoder_norm is not None:
            enc_x = self.encoder_norm(enc_x)

        # Transformer Decoder
        dec_x = decoder_zeros
        dec_pos = self.decoder_pos_embed.tensor
        for layer in self.decoder_layers:
            dec_x = layer(dec_x, enc_x, dec_pos, enc_pos, dec_self_mask, dec_cross_mask)
        dec_x = self.decoder_norm(dec_x)
        actions_hat = self.action_head(dec_x)
        return actions_hat, mu, log_sigma_x2


def act_total_loss(
    actions_hat: ttml.autograd.Tensor,
    actions: ttml.autograd.Tensor,
    loss_mask: ttml.autograd.Tensor,
    valid_count: float,
    mu: Optional[ttml.autograd.Tensor],
    log_sigma_x2: Optional[ttml.autograd.Tensor],
    *,
    latent_dim: int,
    kl_weight: float,
) -> Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor, Optional[ttml.autograd.Tensor]]:
    """Compute exact upstream ACT loss: ``masked_l1_loss + kl_weight * mean_kld``."""
    l1 = masked_l1_loss(actions_hat, actions, loss_mask, valid_count=valid_count)
    if mu is None or log_sigma_x2 is None:
        return l1, l1, None

    # kld_elem = -0.5 * (1 + log_sigma_x2 - mu^2 - exp(log_sigma_x2))
    # mean over batch of sum over latent_dim == -0.5 * latent_dim * (mean(log_sigma_x2 - mu^2 - exp(log_sigma_x2)) + 1)
    mu_sq = ttml.ops.binary.mul(mu, mu)
    exp_log = ttml.ops.unary.exp(log_sigma_x2)
    inner = ttml.ops.binary.sub(ttml.ops.binary.sub(log_sigma_x2, mu_sq), exp_log)
    ones_1 = ttml.autograd.Tensor.from_numpy(
        np.ones((1, 1, 1, 1), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    )
    ones_1.set_requires_grad(False)
    mean_inner_p1 = ttml.ops.binary.add(ttml.ops.unary.mean(inner), ones_1)
    mean_kld = ttml.ops.binary.mul(mean_inner_p1, -0.5 * float(latent_dim))
    total = ttml.ops.binary.add(l1, ttml.ops.binary.mul(mean_kld, float(kl_weight)))
    return total, l1, mean_kld


def extract_act_inputs(
    pt_policy,
    batch: Dict[str, torch.Tensor],
    *,
    latent_eps: Optional[np.ndarray] = None,
    dp_mapper=None,
    sample_weights: Optional[np.ndarray] = None,
    training: bool = True,
    train_backbone: bool = False,
) -> Dict[str, Any]:
    """Run ResNet backbone (frozen or trainable hybrid) + prepare Blackhole ``ttml`` inputs."""
    from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE

    cfg = pt_policy.config
    m = pt_policy.model

    def _upload(arr: np.ndarray, mapper=dp_mapper, requires_grad: bool = False) -> ttml.autograd.Tensor:
        t = ttml.autograd.Tensor.from_numpy(
            np.array(arr, dtype=np.float32, copy=True, order="C"),
            ttnn.Layout.TILE,
            ttnn.DataType.BFLOAT16,
            mapper,
        )
        t.set_requires_grad(requires_grad)
        return t

    images = [batch[k] for k in cfg.image_features] if cfg.image_features else []
    bsize = int(images[0].shape[0]) if images else int(batch[OBS_ENV_STATE].shape[0])

    cam_feat_tt = None
    cam_pos_tt = None
    pt_fmaps: List[torch.Tensor] = []
    n_cam_tokens = 0
    if images:
        feat_list = []
        pos_list = []
        grad_ctx = torch.enable_grad() if (training and train_backbone) else torch.no_grad()
        with grad_ctx:
            for img in images:
                fmap = m.backbone(img)["feature_map"]  # [B, C, H, W]
                if training and train_backbone:
                    pt_fmaps.append(fmap)
                with torch.no_grad():
                    pos2d = m.encoder_cam_feat_pos_embed(fmap).to(dtype=torch.float32)  # [1, D, H, W]
                b_, c_, h_, w_ = fmap.shape
                feat_list.append(fmap.detach().float().permute(0, 2, 3, 1).reshape(b_, h_ * w_, c_))
                pos_list.append(pos2d.permute(0, 2, 3, 1).reshape(1, h_ * w_, pos2d.shape[1]))
        cam_feats_np = torch.cat(feat_list, dim=1).cpu().numpy()  # [B, N_cam*HW, C]
        cam_pos_np = torch.cat(pos_list, dim=1).cpu().numpy()  # [1, N_cam*HW, D]
        n_cam_tokens = int(cam_feats_np.shape[1])
        cam_feat_tt = _upload(cam_feats_np[:, None, :, :], mapper=dp_mapper, requires_grad=(training and train_backbone))
        cam_pos_tt = _upload(cam_pos_np[:, None, :, :], mapper=None)

    with torch.no_grad():
        state_tt = None
        if cfg.robot_state_feature:
            state_np = batch[OBS_STATE].float().cpu().numpy()[:, None, None, :]  # [B, 1, 1, S_dim]
            state_tt = _upload(state_np, mapper=dp_mapper)

        env_state_tt = None
        if cfg.env_state_feature:
            env_np = batch[OBS_ENV_STATE].float().cpu().numpy()[:, None, None, :]
            env_state_tt = _upload(env_np, mapper=dp_mapper)

        n_1d = 1 + (1 if cfg.robot_state_feature else 0) + (1 if cfg.env_state_feature else 0)
        seq_enc = n_1d + n_cam_tokens
        seq_dec = int(cfg.chunk_size)

        enc_mask = make_attention_mask_tensor(np.ones((bsize, seq_enc, seq_enc), dtype=bool), mapper=dp_mapper)
        dec_self_mask = make_attention_mask_tensor(np.ones((bsize, seq_dec, seq_dec), dtype=bool), mapper=dp_mapper)
        dec_cross_mask = make_attention_mask_tensor(np.ones((bsize, seq_dec, seq_enc), dtype=bool), mapper=dp_mapper)
        decoder_zeros = _upload(np.zeros((bsize, 1, seq_dec, int(cfg.dim_model)), dtype=np.float32), mapper=dp_mapper)

        out: Dict[str, Any] = {
            "state": state_tt,
            "env_state": env_state_tt,
            "cam_features": cam_feat_tt,
            "cam_pos_embed": cam_pos_tt,
            "pt_fmaps": pt_fmaps,
            "decoder_zeros": decoder_zeros,
            "enc_mask": enc_mask,
            "dec_self_mask": dec_self_mask,
            "dec_cross_mask": dec_cross_mask,
            "zero_latent": _upload(np.zeros((bsize, 1, 1, int(cfg.latent_dim)), dtype=np.float32), mapper=dp_mapper),
        }

        if training and ACTION in batch:
            actions_np = batch[ACTION].float().cpu().numpy()[:, None, :, :]  # [B, 1, chunk, A]
            action_is_pad = batch.get("action_is_pad")
            if action_is_pad is not None:
                pad_np = action_is_pad.bool().cpu().numpy()  # [B, chunk]
            else:
                pad_np = np.zeros((bsize, seq_dec), dtype=bool)

            # VAE key-padding attention mask: False = valid, True = padded
            n_prefix = 2 if cfg.robot_state_feature else 1
            valid_keys = np.concatenate([np.ones((bsize, n_prefix), dtype=bool), ~pad_np], axis=1)  # [B, S_vae]
            s_vae = valid_keys.shape[1]
            vae_att_bool = np.broadcast_to(valid_keys[:, None, :], (bsize, s_vae, s_vae)).copy()
            out["vae_mask"] = make_attention_mask_tensor(vae_att_bool, mapper=dp_mapper)

            if latent_eps is None:
                eps_np = np.random.standard_normal((bsize, 1, 1, int(cfg.latent_dim))).astype(np.float32)
            else:
                eps_np = np.asarray(latent_eps, dtype=np.float32).reshape(bsize, 1, 1, int(cfg.latent_dim))
            out["latent_eps"] = _upload(eps_np, mapper=dp_mapper)
            out["actions"] = _upload(actions_np, mapper=dp_mapper)

            loss_mask_np = np.broadcast_to((~pad_np).astype(np.float32)[:, None, :, None], actions_np.shape).copy()
            dp_size = ttml.mesh().axis_size("dp") if (dp_mapper is not None and ttml.maybe_mesh() is not None) else 1
            if sample_weights is not None:
                from tt_lerobot.train.train_utils import apply_sample_weights_to_loss_mask

                loss_mask_np, valid_per_shard = apply_sample_weights_to_loss_mask(loss_mask_np, sample_weights, dp_size)
            else:
                valid_per_shard = float(loss_mask_np.sum()) / float(dp_size)
            out["loss_mask"] = _upload(loss_mask_np, mapper=dp_mapper)
            out["valid_count_per_shard"] = valid_per_shard

    return out


def backward_act_backbone(
    cam_feat_tt: Optional[ttml.autograd.Tensor],
    pt_fmaps: List[torch.Tensor],
    *,
    chips: int = 1,
    grad_composer: Any = None,
) -> None:
    """Propagate Blackhole ``d_cam_features`` back into host PyTorch ResNet backbone (1-chip & 4-chip DDP)."""
    if cam_feat_tt is None or not pt_fmaps:
        return
    grad_ttnn = cam_feat_tt.get_grad()
    if chips > 1 and grad_composer is not None:
        d_cam = ttnn.to_torch(grad_ttnn, mesh_composer=grad_composer).float()[:, 0, :, :] / float(chips)
    else:
        d_cam = ttnn.to_torch(grad_ttnn).float()[:, 0, :, :]

    grad_tensors: List[torch.Tensor] = []
    offset = 0
    for fmap in pt_fmaps:
        b_, c_, h_, w_ = fmap.shape
        n_tok = h_ * w_
        g_slice = d_cam[:, offset : offset + n_tok, :].reshape(b_, h_, w_, c_).permute(0, 3, 1, 2).contiguous()
        grad_tensors.append(g_slice.to(device=fmap.device, dtype=fmap.dtype))
        offset += n_tok
    torch.autograd.backward(pt_fmaps, grad_tensors)

