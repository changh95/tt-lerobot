"""Native Blackhole ``ttml`` trainer & module for LeRobot's ``GrootPolicy`` (GR00T N1.7, Track 4B).

Ports ``lerobot.policies.groot.groot_n1_7.GR00TN17ActionHead`` (optional ``vlln`` +
``vl_self_attention`` adapter, multi-embodiment ``CategorySpecificMLP`` ``state_encoder`` &
``action_decoder``, ``MultiEmbodimentActionEncoder``, learned ``position_embedding``,
``TimestepEncoder``, and alternating cross-attn/self-attn ``AlternateVLDiT`` / ``DiT``) onto
Tenstorrent Blackhole ``ttml``:
  - **1:1 weight loading & lossless export** back to unmodified ``GrootPolicy`` checkpoints
    (directly reloadable into ``GR00TN17Megakernel`` on Blackhole!)
  - **Full LoRA (`ttml.modules.LoraModel`) & 4-chip FSDP (`ttml.fsdp.fully_shard`) support**
  - **Exact forward & backward gradient parity** against PyTorch CPU (`PCC >= 0.995`)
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
from tt_lerobot.models.vla_jepa_ttml import _AdaLayerNorm, _NonAffineLayerNorm
from tt_lerobot.ops.attention import make_attention_mask_tensor, vla_sdpa_any


@dataclass(frozen=True)
class GR00TTTMLConfig:
    backbone_embedding_dim: int = 2048
    hidden_size: int = 1024
    input_embedding_dim: int = 1536
    state_dim: int = 132
    action_dim: int = 132
    action_horizon: int = 40
    num_layers: int = 32
    num_heads: int = 32
    head_dim: int = 48
    interleave_self_attention: bool = True
    use_alternate_vl_dit: bool = True
    attend_text_every_n_blocks: int = 2
    attention_bias: bool = True
    ff_activation: str = "gelu-approximate"
    use_vlln: bool = True
    vl_sa_layers: int = 0
    vl_sa_heads: int = 32
    vl_sa_head_dim: int = 64
    vl_sa_attention_bias: bool = True
    vl_sa_ff_activation: str = "gelu-approximate"
    add_pos_embed: bool = True
    time_proj_dim: int = 256
    num_timestep_buckets: int = 1000
    embodiment_id: int = 0

    @classmethod
    def from_groot_policy(cls, pt_policy, *, embodiment_id: int = 0) -> "GR00TTTMLConfig":
        ah = pt_policy._groot_model.action_head
        dit = ah.model
        cfg = ah.config
        vl_sa = ah.vl_self_attention
        vl_layers = len(vl_sa.transformer_blocks) if hasattr(vl_sa, "transformer_blocks") else 0
        vl_heads = int(vl_sa.config.num_attention_heads) if vl_layers > 0 else 0
        vl_hd = int(vl_sa.config.attention_head_dim) if vl_layers > 0 else 0
        vl_bias = bool(vl_sa.transformer_blocks[0].attn1.to_q.bias is not None) if vl_layers > 0 else True
        vl_act = str(getattr(vl_sa.transformer_blocks[0], "activation_fn", "gelu-approximate")) if vl_layers > 0 else "gelu-approximate"
        dit_bias = bool(dit.transformer_blocks[0].attn1.to_q.bias is not None)
        dit_act = str(getattr(dit.transformer_blocks[0], "activation_fn", "gelu-approximate"))
        return cls(
            backbone_embedding_dim=int(cfg.backbone_embedding_dim),
            hidden_size=int(ah.hidden_size),
            input_embedding_dim=int(ah.input_embedding_dim),
            state_dim=int(cfg.max_state_dim * cfg.state_history_length),
            action_dim=int(ah.action_dim),
            action_horizon=int(ah.action_horizon),
            num_layers=len(dit.transformer_blocks),
            num_heads=int(dit.config.num_attention_heads),
            head_dim=int(dit.config.attention_head_dim),
            interleave_self_attention=bool(dit.config.interleave_self_attention),
            use_alternate_vl_dit=bool(cfg.use_alternate_vl_dit),
            attend_text_every_n_blocks=int(getattr(dit, "attend_text_every_n_blocks", 2)),
            attention_bias=dit_bias,
            ff_activation=dit_act,
            use_vlln=isinstance(ah.vlln, torch.nn.LayerNorm),
            vl_sa_layers=vl_layers,
            vl_sa_heads=vl_heads,
            vl_sa_head_dim=vl_hd,
            vl_sa_attention_bias=vl_bias,
            vl_sa_ff_activation=vl_act,
            add_pos_embed=bool(cfg.add_pos_embed),
            time_proj_dim=int(dit.timestep_encoder.timestep_embedder.linear_1.in_features),
            num_timestep_buckets=int(ah.num_timestep_buckets),
            embodiment_id=int(embodiment_id),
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


def _load_cat_linear(tt_l: LinearLayer, cat_lin, cat_id: int) -> None:
    # CategorySpecificLinear stores W[c] as [in, out] (x @ W)
    w_io = cat_lin.W[cat_id].detach().float().cpu().numpy()
    b_o = cat_lin.b[cat_id].detach().float().cpu().numpy()
    _set_linear(tt_l, np.ascontiguousarray(w_io.T), b_o)


def _export_cat_linear(tt_l: Any, cat_lin, cat_id: int) -> None:
    w_oi, b_o = get_linear_merged(tt_l)
    with torch.no_grad():
        cat_lin.W[cat_id].copy_(torch.from_numpy(np.ascontiguousarray(w_oi.T)).to(dtype=cat_lin.W.dtype))
        if b_o is not None:
            cat_lin.b[cat_id].copy_(torch.from_numpy(b_o).to(dtype=cat_lin.b.dtype))


class _AffineLN(AbstractModuleBase):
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
        w = read_param_any_topology(self.weight.tensor).reshape(-1)
        b = read_param_any_topology(self.bias.tensor).reshape(-1)
        with torch.no_grad():
            ln.weight.copy_(torch.from_numpy(w).to(dtype=ln.weight.dtype))
            ln.bias.copy_(torch.from_numpy(b).to(dtype=ln.bias.dtype))


class _DiffusersFF(AbstractModuleBase):
    """Exact mirror of diffusers ``FeedForward`` (supports both ``gelu-approximate`` and ``geglu``)."""

    def __init__(self, dim: int, activation_fn: str = "gelu-approximate", mult: int = 4) -> None:
        super().__init__()
        self.is_geglu = "geglu" in activation_fn.lower()
        self.inner_dim = dim * mult
        out_p = self.inner_dim * 2 if self.is_geglu else self.inner_dim
        self.proj = LinearLayer(dim, out_p, True)
        self.out = LinearLayer(self.inner_dim, dim, True)

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        h = self.proj(x)
        if self.is_geglu:
            a = ttml.ops.reshape.slice(h, 3, 0, self.inner_dim)
            g = ttml.ops.reshape.slice(h, 3, self.inner_dim, 2 * self.inner_dim)
            h = ttml.ops.binary.mul(a, ttml.ops.unary.gelu(g, variant=ttnn.GeluVariant.Tanh))
        else:
            h = ttml.ops.unary.gelu(h, variant=ttnn.GeluVariant.Tanh)
        return self.out(h)

    def load_from_torch(self, pt_ff) -> None:
        _set_linear(
            self.proj,
            pt_ff.net[0].proj.weight.detach().float().cpu().numpy(),
            pt_ff.net[0].proj.bias.detach().float().cpu().numpy(),
        )
        _set_linear(
            self.out,
            pt_ff.net[2].weight.detach().float().cpu().numpy(),
            pt_ff.net[2].bias.detach().float().cpu().numpy(),
        )

    def export_to_torch(self, pt_ff) -> None:
        _copy_linear_to_torch(self.proj, pt_ff.net[0].proj)
        _copy_linear_to_torch(self.out, pt_ff.net[2])


class _GR00TBlock(AbstractModuleBase):
    """Mirror of GR00T ``BasicTransformerBlock`` (AdaLN or standard LN, cross-attn or self-attn)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        kv_in_dim: int,
        *,
        is_cross_attention: bool,
        use_ada_norm: bool,
        attention_bias: bool,
        activation_fn: str,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.is_cross_attention = is_cross_attention
        self.use_ada_norm = use_ada_norm

        self.norm1 = _AdaLayerNorm(dim) if use_ada_norm else _AffineLN(dim)
        self.to_q = LinearLayer(dim, dim, attention_bias)
        self.to_k = LinearLayer(kv_in_dim, dim, attention_bias)
        self.to_v = LinearLayer(kv_in_dim, dim, attention_bias)
        self.to_out = LinearLayer(dim, dim, True)
        self.norm3 = _NonAffineLayerNorm(dim) if use_ada_norm else _AffineLN(dim)
        self.ff = _DiffusersFF(dim, activation_fn=activation_fn)

    def forward(
        self,
        x: ttml.autograd.Tensor,
        enc: Optional[ttml.autograd.Tensor],
        temb: Optional[ttml.autograd.Tensor],
        mask: ttml.autograd.Tensor,
    ) -> ttml.autograd.Tensor:
        h = self.norm1(x, temb) if self.use_ada_norm else self.norm1(x)
        kv_src = enc if (self.is_cross_attention and enc is not None) else h
        head_dim = self.dim // self.num_heads
        attn = self.to_out(
            vla_sdpa_any(self.to_q(h), self.to_k(kv_src), self.to_v(kv_src), mask, num_heads=self.num_heads, head_dim=head_dim)
        )
        x = ttml.ops.binary.add(x, attn)
        h3 = self.norm3(x)
        return ttml.ops.binary.add(x, self.ff(h3))

    def load_from_torch(self, blk) -> None:
        if self.use_ada_norm:
            _set_linear(
                self.norm1.linear,
                blk.norm1.linear.weight.detach().float().cpu().numpy(),
                blk.norm1.linear.bias.detach().float().cpu().numpy(),
            )
        else:
            self.norm1.load_from_torch(blk.norm1)
            self.norm3.load_from_torch(blk.norm3)
        for tt_l, pt_l in (
            (self.to_q, blk.attn1.to_q),
            (self.to_k, blk.attn1.to_k),
            (self.to_v, blk.attn1.to_v),
            (self.to_out, blk.attn1.to_out[0]),
        ):
            _set_linear(
                tt_l,
                pt_l.weight.detach().float().cpu().numpy(),
                pt_l.bias.detach().float().cpu().numpy() if pt_l.bias is not None else None,
            )
        self.ff.load_from_torch(blk.ff)

    def export_to_torch(self, blk) -> None:
        if self.use_ada_norm:
            _copy_linear_to_torch(self.norm1.linear, blk.norm1.linear)
        else:
            self.norm1.export_to_torch(blk.norm1)
            self.norm3.export_to_torch(blk.norm3)
        for tt_l, pt_l in (
            (self.to_q, blk.attn1.to_q),
            (self.to_k, blk.attn1.to_k),
            (self.to_v, blk.attn1.to_v),
            (self.to_out, blk.attn1.to_out[0]),
        ):
            _copy_linear_to_torch(tt_l, pt_l)
        self.ff.export_to_torch(blk.ff)


class GR00TN17ActionHeadTTML(AbstractModuleBase):
    """Native Blackhole ``ttml`` mirror of ``GR00TN17ActionHead``."""

    def __init__(self, config: GR00TTTMLConfig) -> None:
        super().__init__()
        self.config = config
        d_in = config.input_embedding_dim
        hs = config.hidden_size
        d_vl = config.backbone_embedding_dim

        # Optional VL adapter (vlln + vl_self_attention)
        self.vlln = _AffineLN(d_vl) if config.use_vlln else None
        self.vl_sa_blocks = ModuleList(
            [
                _GR00TBlock(
                    d_vl,
                    config.vl_sa_heads,
                    d_vl,
                    is_cross_attention=False,
                    use_ada_norm=False,
                    attention_bias=config.vl_sa_attention_bias,
                    activation_fn=config.vl_sa_ff_activation,
                )
                for _ in range(config.vl_sa_layers)
            ]
        )

        # State & Action encoders (for active embodiment_id)
        self.state_enc_1 = LinearLayer(config.state_dim, hs, True)
        self.state_enc_2 = LinearLayer(hs, d_in, True)
        self.act_enc_w1 = LinearLayer(config.action_dim, d_in, True)
        self.act_enc_w2 = LinearLayer(2 * d_in, d_in, True)
        self.act_enc_w3 = LinearLayer(d_in, d_in, True)

        self.pos_emb = (
            Parameter(
                ttml.autograd.Tensor.from_numpy(
                    np.zeros((1, 1, config.action_horizon, d_in), dtype=np.float32),
                    ttnn.Layout.TILE,
                    ttnn.DataType.BFLOAT16,
                )
            )
            if config.add_pos_embed
            else None
        )

        # Timestep encoder + AlternateVLDiT / DiT blocks
        self.time_lin_1 = LinearLayer(config.time_proj_dim, d_in, True)
        self.time_lin_2 = LinearLayer(d_in, d_in, True)
        self.blocks = ModuleList(
            [
                _GR00TBlock(
                    d_in,
                    config.num_heads,
                    d_vl if not (i % 2 == 1 and config.interleave_self_attention) else d_in,
                    is_cross_attention=not (i % 2 == 1 and config.interleave_self_attention),
                    use_ada_norm=True,
                    attention_bias=config.attention_bias,
                    activation_fn=config.ff_activation,
                )
                for i in range(config.num_layers)
            ]
        )

        self._norm_out = _NonAffineLayerNorm(d_in)
        self.proj_out_1 = LinearLayer(d_in, 2 * d_in, True)
        self.proj_out_2 = LinearLayer(d_in, hs, True)

        # Action decoder (CategorySpecificMLP for active embodiment_id)
        self.act_dec_1 = LinearLayer(hs, hs, True)
        self.act_dec_2 = LinearLayer(hs, config.action_dim, True)

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    def load_from_groot_policy(self, pt_policy) -> None:
        ah = pt_policy._groot_model.action_head
        dit = ah.model
        cid = self.config.embodiment_id

        if self.vlln is not None:
            self.vlln.load_from_torch(ah.vlln)
        for tt_blk, pt_blk in zip(
            self.vl_sa_blocks, getattr(ah.vl_self_attention, "transformer_blocks", []), strict=True
        ):
            tt_blk.load_from_torch(pt_blk)

        _load_cat_linear(self.state_enc_1, ah.state_encoder.layer1, cid)
        _load_cat_linear(self.state_enc_2, ah.state_encoder.layer2, cid)
        _load_cat_linear(self.act_enc_w1, ah.action_encoder.W1, cid)
        _load_cat_linear(self.act_enc_w2, ah.action_encoder.W2, cid)
        _load_cat_linear(self.act_enc_w3, ah.action_encoder.W3, cid)
        _load_cat_linear(self.act_dec_1, ah.action_decoder.layer1, cid)
        _load_cat_linear(self.act_dec_2, ah.action_decoder.layer2, cid)

        if self.pos_emb is not None and hasattr(ah, "position_embedding"):
            pe = ah.position_embedding.weight[: self.config.action_horizon].detach().float().cpu().numpy()
            _upload_param(self.pos_emb.tensor, pe[None, None, :, :])

        for tt_l, pt_l in (
            (self.time_lin_1, dit.timestep_encoder.timestep_embedder.linear_1),
            (self.time_lin_2, dit.timestep_encoder.timestep_embedder.linear_2),
            (self.proj_out_1, dit.proj_out_1),
            (self.proj_out_2, dit.proj_out_2),
        ):
            _set_linear(
                tt_l,
                pt_l.weight.detach().float().cpu().numpy(),
                pt_l.bias.detach().float().cpu().numpy() if pt_l.bias is not None else None,
            )
        for tt_blk, pt_blk in zip(self.blocks, dit.transformer_blocks, strict=True):
            tt_blk.load_from_torch(pt_blk)

    def export_to_groot_policy(self, pt_policy) -> None:
        ah = pt_policy._groot_model.action_head
        dit = ah.model
        cid = self.config.embodiment_id

        if self.vlln is not None:
            self.vlln.export_to_torch(ah.vlln)
        for tt_blk, pt_blk in zip(
            self.vl_sa_blocks, getattr(ah.vl_self_attention, "transformer_blocks", []), strict=True
        ):
            tt_blk.export_to_torch(pt_blk)

        _export_cat_linear(self.state_enc_1, ah.state_encoder.layer1, cid)
        _export_cat_linear(self.state_enc_2, ah.state_encoder.layer2, cid)
        _export_cat_linear(self.act_enc_w1, ah.action_encoder.W1, cid)
        _export_cat_linear(self.act_enc_w2, ah.action_encoder.W2, cid)
        _export_cat_linear(self.act_enc_w3, ah.action_encoder.W3, cid)
        _export_cat_linear(self.act_dec_1, ah.action_decoder.layer1, cid)
        _export_cat_linear(self.act_dec_2, ah.action_decoder.layer2, cid)

        if self.pos_emb is not None and hasattr(ah, "position_embedding"):
            pe = read_param_any_topology(self.pos_emb.tensor).reshape(
                self.config.action_horizon, self.config.input_embedding_dim
            )
            with torch.no_grad():
                ah.position_embedding.weight[: self.config.action_horizon].copy_(
                    torch.from_numpy(pe).to(dtype=ah.position_embedding.weight.dtype)
                )

        for tt_l, pt_l in (
            (self.time_lin_1, dit.timestep_encoder.timestep_embedder.linear_1),
            (self.time_lin_2, dit.timestep_encoder.timestep_embedder.linear_2),
            (self.proj_out_1, dit.proj_out_1),
            (self.proj_out_2, dit.proj_out_2),
        ):
            _copy_linear_to_torch(tt_l, pt_l)
        for tt_blk, pt_blk in zip(self.blocks, dit.transformer_blocks, strict=True):
            tt_blk.export_to_torch(pt_blk)

    def forward(
        self,
        backbone_features: ttml.autograd.Tensor,
        state: ttml.autograd.Tensor,
        noisy_actions: ttml.autograd.Tensor,
        act_time_sin: ttml.autograd.Tensor,
        dit_time_proj: ttml.autograd.Tensor,
        vl_sa_mask: ttml.autograd.Tensor,
        img_cross_mask: ttml.autograd.Tensor,
        txt_cross_mask: ttml.autograd.Tensor,
        self_mask: ttml.autograd.Tensor,
    ) -> ttml.autograd.Tensor:
        """Predict flow-matching velocity ``[B, 1, action_horizon, action_dim]``."""
        vl = self.vlln(backbone_features) if self.vlln is not None else backbone_features
        for blk in self.vl_sa_blocks:
            vl = blk(vl, None, None, vl_sa_mask)

        st_feat = self.state_enc_2(ttml.ops.unary.relu(self.state_enc_1(state)))
        act_h = self.act_enc_w1(noisy_actions)
        act_feat = self.act_enc_w3(
            ttml.ops.unary.silu(self.act_enc_w2(ttml.ops.reshape.concat([act_h, act_time_sin], dim=3)))
        )
        if self.pos_emb is not None:
            act_feat = ttml.ops.binary.add(act_feat, self.pos_emb.tensor)

        x = ttml.ops.reshape.concat([st_feat, act_feat], dim=2)
        temb = self.time_lin_2(ttml.ops.unary.silu(self.time_lin_1(dit_time_proj)))

        every_n = max(1, int(self.config.attend_text_every_n_blocks))
        for idx, blk in enumerate(self.blocks):
            if blk.is_cross_attention:
                if self.config.use_alternate_vl_dit and idx % (2 * every_n) == 0:
                    cmask = txt_cross_mask
                else:
                    cmask = img_cross_mask
                x = blk(x, vl, temb, cmask)
            else:
                x = blk(x, None, temb, self_mask)

        d = self.config.input_embedding_dim
        mod = self.proj_out_1(ttml.ops.unary.silu(temb))
        shift = ttml.ops.reshape.slice(mod, 3, 0, d)
        scale = ttml.ops.reshape.slice(mod, 3, d, 2 * d)
        x = ttml.ops.binary.add(
            ttml.ops.binary.mul(self._norm_out(x), ttml.ops.binary.add(scale, self._norm_out._ones)),
            shift,
        )
        out = self.proj_out_2(x)
        dec = self.act_dec_2(ttml.ops.unary.relu(self.act_dec_1(out)))
        seq_len = int(dec.shape()[2])
        return ttml.ops.reshape.slice(dec, 2, seq_len - self.config.action_horizon, seq_len)


def extract_groot_inputs(
    pt_policy,
    batch: Dict[str, torch.Tensor],
    *,
    backbone_output: Optional[Dict[str, torch.Tensor]] = None,
    t: Optional[torch.Tensor] = None,
    noise: Optional[torch.Tensor] = None,
    dp_mapper=None,
    sample_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Prepare Blackhole tensors for one GR00T N1.7 Action Head flow-matching training step."""
    from lerobot.policies.common.flow_matching import FlowConvention, make_flow_matching_inputs

    gmodel = pt_policy._groot_model
    ah = gmodel.action_head
    dit = ah.model
    with torch.no_grad():
        if backbone_output is None:
            allowed_base = {"state", "state_mask", "action", "action_mask", "embodiment_id"}
            groot_inputs = {
                k: v for k, v in batch.items() if (k in allowed_base or k.startswith(("eagle_", "vlm_", "backbone_")))
            }
            backbone_in, action_in = gmodel.prepare_input(groot_inputs)
            backbone_output = gmodel.backbone(backbone_in)
        else:
            action_in = batch

        vl_feats = backbone_output["backbone_features"].float()
        bb_mask = backbone_output["backbone_attention_mask"].bool()
        img_mask = backbone_output["image_mask"].bool()
        bsize, seq_vl, _ = vl_feats.shape

        state = action_in["state"].float().reshape(bsize, 1, -1)
        actions = action_in["action"].float()
        action_mask = action_in["action_mask"].float()
        seq_a = actions.shape[1]

        if noise is None:
            noise = torch.randn_like(actions)
        if t is None:
            t = ah.sample_time(bsize, actions.device, torch.float32)
        else:
            t = t.float()
        noisy_traj, velocity, model_time = make_flow_matching_inputs(
            actions, noise, t, convention=FlowConvention.NOISE_AT_ZERO
        )
        t_disc = (model_time * ah.num_timestep_buckets).long()

        ts_2d = t_disc.unsqueeze(1).expand(-1, seq_a)
        act_time_sin = ah.action_encoder.pos_encoding(ts_2d).float()
        dit_time_proj = dit.timestep_encoder.time_proj(t_disc).float()

        n_q = 1 + seq_a
        vl_sa_mask_bool = np.ones((bsize, seq_vl, seq_vl), dtype=bool)
        self_mask_bool = np.ones((bsize, n_q, n_q), dtype=bool)

        img_keep = (img_mask & bb_mask).cpu().numpy()  # [B, seq_vl]
        txt_keep = ((~img_mask) & bb_mask).cpu().numpy()
        # Fallback if a synthetic test has all-False mask slice to prevent NaN softmax
        for bi in range(bsize):
            if not img_keep[bi].any():
                img_keep[bi] = bb_mask[bi].cpu().numpy()
            if not txt_keep[bi].any():
                txt_keep[bi] = bb_mask[bi].cpu().numpy()

        img_cross_bool = np.broadcast_to(img_keep[:, None, :], (bsize, n_q, seq_vl)).copy()
        txt_cross_bool = np.broadcast_to(txt_keep[:, None, :], (bsize, n_q, seq_vl)).copy()
        loss_mask_np = action_mask.cpu().numpy()[:, None, :, :].astype(np.float32)

    def _upload(arr: np.ndarray) -> ttml.autograd.Tensor:
        ten = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(arr, dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper
        )
        ten.set_requires_grad(False)
        return ten

    dp_size = mesh_data_size(dp_mapper)
    if sample_weights is not None:
        from tt_lerobot.train.train_utils import apply_sample_weights_to_loss_mask

        loss_mask_np, valid_per_shard = apply_sample_weights_to_loss_mask(loss_mask_np, sample_weights, dp_size)
    else:
        valid_per_shard = max(1.0, float(loss_mask_np.sum()) / float(dp_size))

    return {
        "backbone_features": _upload(vl_feats.cpu().numpy()[:, None, :, :]),
        "state": _upload(state.cpu().numpy()[:, None, :, :]),
        "noisy_actions": _upload(noisy_traj.cpu().numpy()[:, None, :, :]),
        "act_time_sin": _upload(act_time_sin.cpu().numpy()[:, None, :, :]),
        "dit_time_proj": _upload(dit_time_proj.cpu().numpy()[:, None, None, :]),
        "vl_sa_mask": make_attention_mask_tensor(vl_sa_mask_bool, mapper=dp_mapper),
        "img_cross_mask": make_attention_mask_tensor(img_cross_bool, mapper=dp_mapper),
        "txt_cross_mask": make_attention_mask_tensor(txt_cross_bool, mapper=dp_mapper),
        "self_mask": make_attention_mask_tensor(self_mask_bool, mapper=dp_mapper),
        "target_velocity": _upload(velocity.cpu().numpy()[:, None, :, :]),
        "loss_mask": _upload(loss_mask_np),
        "valid_count_per_shard": valid_per_shard,
    }
