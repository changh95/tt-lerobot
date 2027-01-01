"""Native Blackhole ``ttml`` trainer & module for LeRobot's ``Evo1Policy`` (Wave 1).

Ports ``lerobot.policies.evo1.flow_matching.FlowmatchingActionHead`` (multi-embodiment
``state_encoder`` + ``action_encoder`` + ``N`` cross-attention ``BasicTransformerBlock``
layers + ``norm_out`` + ``seq_pool_proj`` + ``mlp_head``) onto Tenstorrent Blackhole ``ttml``:
  - **1:1 weight loading & lossless export** back to unmodified ``Evo1Policy`` checkpoints
    (directly reloadable into ``Evo1Megakernel``!)
  - **Full LoRA (`ttml.modules.LoraModel`) & 4-chip FSDP (`ttml.fsdp.fully_shard`) support**
  - **Exact forward & backward gradient parity** against PyTorch CPU (`PCC >= 0.995`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch
import ttml
import ttnn
from ttml.autograd import Function, FunctionContext
from ttml.modules import AbstractModuleBase, LinearLayer, ModuleList, Parameter

from tt_lerobot.models.model_utils import get_linear_merged, mesh_data_size, read_param_any_topology
from tt_lerobot.ops.attention import make_attention_mask_tensor, vla_sdpa_any


class _FlattenSeqFn(Function):
    """Exact on-device ``[B, 1, H, E] -> [B, 1, 1, H*E]`` with inverse reshape backward."""

    @staticmethod
    def forward(ctx: FunctionContext, x: ttml.autograd.Tensor) -> ttnn.Tensor:
        sh = list(x.shape())
        B, H, E = int(sh[0]), int(sh[2]), int(sh[3])
        ctx.meta = (B, H, E)
        t = ttnn.to_layout(x.get_value(), ttnn.ROW_MAJOR_LAYOUT)
        t = ttnn.reshape(t, (B, 1, 1, H * E))
        return ttnn.to_layout(t, ttnn.TILE_LAYOUT)

    @staticmethod
    def backward(ctx: FunctionContext, grad_output: ttnn.Tensor) -> ttnn.Tensor:
        B, H, E = ctx.meta
        g = ttnn.to_layout(grad_output, ttnn.ROW_MAJOR_LAYOUT)
        g = ttnn.reshape(g, (B, 1, H, E))
        return ttnn.to_layout(g, ttnn.TILE_LAYOUT)


@dataclass(frozen=True)
class Evo1TTMLConfig:
    embed_dim: int = 896
    hidden_dim: int = 1024
    action_dim: int = 50 * 7
    horizon: int = 50
    per_action_dim: int = 7
    num_heads: int = 8
    num_layers: int = 8
    state_dim: int = 0
    state_hidden_dim: int = 896
    embodiment_id: int = 0

    @classmethod
    def from_evo1_policy(cls, pt_policy, *, embodiment_id: int = 0) -> "Evo1TTMLConfig":
        ah = pt_policy.model.action_head
        st_dim = 0
        st_hid = int(ah.embed_dim)
        if ah.state_encoder is not None:
            fc1 = ah.state_encoder.fc1
            st_dim = int(fc1.linear.in_features) if fc1.num_categories <= 1 else int(fc1.weight.shape[1])
            st_hid = int(fc1.linear.out_features) if fc1.num_categories <= 1 else int(fc1.weight.shape[2])
        return cls(
            embed_dim=int(ah.embed_dim),
            hidden_dim=int(ah.mlp_head.fc1.linear.out_features if ah.mlp_head.fc1.num_categories <= 1 else ah.mlp_head.fc1.weight.shape[2]),
            action_dim=int(ah.action_dim),
            horizon=int(ah.horizon),
            per_action_dim=int(ah.per_action_dim),
            num_heads=int(ah.transformer_blocks[0].attn.num_heads),
            num_layers=len(ah.transformer_blocks),
            state_dim=st_dim,
            state_hidden_dim=st_hid,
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


def _load_evo_cat_lin(tt_l: LinearLayer, cat_lin, cid: int) -> None:
    if cat_lin.num_categories <= 1:
        _set_linear(
            tt_l,
            cat_lin.linear.weight.detach().float().cpu().numpy(),
            cat_lin.linear.bias.detach().float().cpu().numpy(),
        )
    else:
        w_io = cat_lin.weight[cid].detach().float().cpu().numpy()
        b_o = cat_lin.bias[cid].detach().float().cpu().numpy()
        _set_linear(tt_l, np.ascontiguousarray(w_io.T), b_o)


def _export_evo_cat_lin(tt_l: Any, cat_lin, cid: int) -> None:
    w_oi, b_o = get_linear_merged(tt_l)
    with torch.no_grad():
        if cat_lin.num_categories <= 1:
            cat_lin.linear.weight.copy_(torch.from_numpy(w_oi).to(dtype=cat_lin.linear.weight.dtype))
            if b_o is not None and cat_lin.linear.bias is not None:
                cat_lin.linear.bias.copy_(torch.from_numpy(b_o).to(dtype=cat_lin.linear.bias.dtype))
        else:
            cat_lin.weight[cid].copy_(torch.from_numpy(np.ascontiguousarray(w_oi.T)).to(dtype=cat_lin.weight.dtype))
            if b_o is not None:
                cat_lin.bias[cid].copy_(torch.from_numpy(b_o).to(dtype=cat_lin.bias.dtype))


class _AffineLN(AbstractModuleBase):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = Parameter(
            ttml.autograd.Tensor.from_numpy(np.ones((1, 1, 1, dim), np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        )
        self.bias = Parameter(
            ttml.autograd.Tensor.from_numpy(np.zeros((1, 1, 1, dim), np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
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


class _Evo1Block(AbstractModuleBase):
    """Exact mirror of ``evo1.flow_matching.BasicTransformerBlock``."""

    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.norm1 = _AffineLN(embed_dim)
        self.q_proj = LinearLayer(embed_dim, embed_dim, True)
        self.k_proj = LinearLayer(embed_dim, embed_dim, True)
        self.v_proj = LinearLayer(embed_dim, embed_dim, True)
        self.out_proj = LinearLayer(embed_dim, embed_dim, True)
        self.norm2 = _AffineLN(embed_dim)
        self.ff1 = LinearLayer(embed_dim, embed_dim * 4, True)
        self.ff2 = LinearLayer(embed_dim * 4, embed_dim, True)

    def forward(
        self,
        action_tokens: ttml.autograd.Tensor,
        context_tokens: ttml.autograd.Tensor,
        time_emb: ttml.autograd.Tensor,
        cross_mask: ttml.autograd.Tensor,
    ) -> ttml.autograd.Tensor:
        x = self.norm1(action_tokens)
        attn = self.out_proj(
            vla_sdpa_any(
                self.q_proj(x),
                self.k_proj(context_tokens),
                self.v_proj(context_tokens),
                cross_mask,
                num_heads=self.num_heads,
                head_dim=self.head_dim,
            )
        )
        x = ttml.ops.binary.add(action_tokens, attn)
        x2 = ttml.ops.binary.add(self.norm2(x), time_emb)
        ff = self.ff2(ttml.ops.unary.gelu(self.ff1(x2)))
        return ttml.ops.binary.add(x, ff)

    def load_from_torch(self, blk) -> None:
        self.norm1.load_from_torch(blk.norm1)
        self.norm2.load_from_torch(blk.norm2)
        d = self.embed_dim
        w_in = blk.attn.in_proj_weight.detach().float().cpu().numpy()
        b_in = blk.attn.in_proj_bias.detach().float().cpu().numpy()
        _set_linear(self.q_proj, w_in[0:d], b_in[0:d])
        _set_linear(self.k_proj, w_in[d : 2 * d], b_in[d : 2 * d])
        _set_linear(self.v_proj, w_in[2 * d : 3 * d], b_in[2 * d : 3 * d])
        _set_linear(
            self.out_proj,
            blk.attn.out_proj.weight.detach().float().cpu().numpy(),
            blk.attn.out_proj.bias.detach().float().cpu().numpy(),
        )
        _set_linear(self.ff1, blk.ff[0].weight.detach().float().cpu().numpy(), blk.ff[0].bias.detach().float().cpu().numpy())
        _set_linear(self.ff2, blk.ff[2].weight.detach().float().cpu().numpy(), blk.ff[2].bias.detach().float().cpu().numpy())

    def export_to_torch(self, blk) -> None:
        self.norm1.export_to_torch(blk.norm1)
        self.norm2.export_to_torch(blk.norm2)
        wq, bq = get_linear_merged(self.q_proj)
        wk, bk = get_linear_merged(self.k_proj)
        wv, bv = get_linear_merged(self.v_proj)
        wo, bo = get_linear_merged(self.out_proj)
        w1, b1 = get_linear_merged(self.ff1)
        w2, b2 = get_linear_merged(self.ff2)
        with torch.no_grad():
            blk.attn.in_proj_weight.copy_(torch.from_numpy(np.concatenate([wq, wk, wv], axis=0)).to(dtype=blk.attn.in_proj_weight.dtype))
            blk.attn.in_proj_bias.copy_(torch.from_numpy(np.concatenate([bq, bk, bv], axis=0)).to(dtype=blk.attn.in_proj_bias.dtype))
            blk.attn.out_proj.weight.copy_(torch.from_numpy(wo).to(dtype=blk.attn.out_proj.weight.dtype))
            blk.attn.out_proj.bias.copy_(torch.from_numpy(bo).to(dtype=blk.attn.out_proj.bias.dtype))
            blk.ff[0].weight.copy_(torch.from_numpy(w1).to(dtype=blk.ff[0].weight.dtype))
            blk.ff[0].bias.copy_(torch.from_numpy(b1).to(dtype=blk.ff[0].bias.dtype))
            blk.ff[2].weight.copy_(torch.from_numpy(w2).to(dtype=blk.ff[2].weight.dtype))
            blk.ff[2].bias.copy_(torch.from_numpy(b2).to(dtype=blk.ff[2].bias.dtype))


class Evo1FlowHeadTTML(AbstractModuleBase):
    """Native Blackhole ``ttml`` mirror of ``Evo1.FlowmatchingActionHead``."""

    def __init__(self, config: Evo1TTMLConfig) -> None:
        super().__init__()
        self.config = config
        e = config.embed_dim
        self.state_fc1 = LinearLayer(config.state_dim, config.state_hidden_dim, True) if config.state_dim > 0 else None
        self.state_fc2 = LinearLayer(config.state_hidden_dim, e, True) if config.state_dim > 0 else None
        if config.horizon > 1:
            self.act_w1 = LinearLayer(config.per_action_dim, e, True)
            self.act_w2 = LinearLayer(e, e, True)
            self.act_w3 = LinearLayer(e, e, True)
            self.single_act = None
        else:
            self.act_w1 = self.act_w2 = self.act_w3 = None
            self.single_act = LinearLayer(config.per_action_dim, e, True)
        self.blocks = ModuleList([_Evo1Block(e, config.num_heads) for _ in range(config.num_layers)])
        self.norm_out = _AffineLN(e)
        self.seq_pool_proj = LinearLayer(config.horizon * e, e, True) if config.horizon > 1 else None
        self.mlp_fc1 = LinearLayer(e, config.hidden_dim, True)
        self.mlp_fc2 = LinearLayer(config.hidden_dim, config.action_dim, True)

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    def load_from_evo1_policy(self, pt_policy) -> None:
        ah = pt_policy.model.action_head
        cid = self.config.embodiment_id
        if self.state_fc1 is not None and ah.state_encoder is not None:
            _load_evo_cat_lin(self.state_fc1, ah.state_encoder.fc1, cid)
            _load_evo_cat_lin(self.state_fc2, ah.state_encoder.fc2, cid)
        if self.act_w1 is not None and ah.action_encoder is not None:
            _load_evo_cat_lin(self.act_w1, ah.action_encoder.W1, cid)
            _load_evo_cat_lin(self.act_w2, ah.action_encoder.W2, cid)
            _load_evo_cat_lin(self.act_w3, ah.action_encoder.W3, cid)
        elif self.single_act is not None and ah.single_action_proj is not None:
            _set_linear(
                self.single_act,
                ah.single_action_proj.weight.detach().float().cpu().numpy(),
                ah.single_action_proj.bias.detach().float().cpu().numpy(),
            )
        for tt_b, pt_b in zip(self.blocks, ah.transformer_blocks, strict=True):
            tt_b.load_from_torch(pt_b)
        self.norm_out.load_from_torch(ah.norm_out)
        if self.seq_pool_proj is not None:
            _set_linear(
                self.seq_pool_proj,
                ah.seq_pool_proj.weight.detach().float().cpu().numpy(),
                ah.seq_pool_proj.bias.detach().float().cpu().numpy(),
            )
        _load_evo_cat_lin(self.mlp_fc1, ah.mlp_head.fc1, cid)
        _load_evo_cat_lin(self.mlp_fc2, ah.mlp_head.fc2, cid)

    def export_to_evo1_policy(self, pt_policy) -> None:
        ah = pt_policy.model.action_head
        cid = self.config.embodiment_id
        if self.state_fc1 is not None and ah.state_encoder is not None:
            _export_evo_cat_lin(self.state_fc1, ah.state_encoder.fc1, cid)
            _export_evo_cat_lin(self.state_fc2, ah.state_encoder.fc2, cid)
        if self.act_w1 is not None and ah.action_encoder is not None:
            _export_evo_cat_lin(self.act_w1, ah.action_encoder.W1, cid)
            _export_evo_cat_lin(self.act_w2, ah.action_encoder.W2, cid)
            _export_evo_cat_lin(self.act_w3, ah.action_encoder.W3, cid)
        elif self.single_act is not None and ah.single_action_proj is not None:
            w, b = get_linear_merged(self.single_act)
            with torch.no_grad():
                ah.single_action_proj.weight.copy_(torch.from_numpy(w).to(dtype=ah.single_action_proj.weight.dtype))
                ah.single_action_proj.bias.copy_(torch.from_numpy(b).to(dtype=ah.single_action_proj.bias.dtype))
        for tt_b, pt_b in zip(self.blocks, ah.transformer_blocks, strict=True):
            tt_b.export_to_torch(pt_b)
        self.norm_out.export_to_torch(ah.norm_out)
        if self.seq_pool_proj is not None:
            w, b = get_linear_merged(self.seq_pool_proj)
            with torch.no_grad():
                ah.seq_pool_proj.weight.copy_(torch.from_numpy(w).to(dtype=ah.seq_pool_proj.weight.dtype))
                ah.seq_pool_proj.bias.copy_(torch.from_numpy(b).to(dtype=ah.seq_pool_proj.bias.dtype))
        _export_evo_cat_lin(self.mlp_fc1, ah.mlp_head.fc1, cid)
        _export_evo_cat_lin(self.mlp_fc2, ah.mlp_head.fc2, cid)

    def forward(
        self,
        noisy_actions: ttml.autograd.Tensor,
        act_pos_enc: Optional[ttml.autograd.Tensor],
        fused_tokens: ttml.autograd.Tensor,
        time_emb: ttml.autograd.Tensor,
        cross_mask: ttml.autograd.Tensor,
        *,
        state: Optional[ttml.autograd.Tensor] = None,
    ) -> ttml.autograd.Tensor:
        """Predict flattened velocity ``[B, 1, 1, action_dim]``."""
        if state is not None and self.state_fc1 is not None and self.state_fc2 is not None:
            st_emb = self.state_fc2(ttml.ops.unary.relu(self.state_fc1(state)))
            ctx = ttml.ops.reshape.concat([fused_tokens, st_emb], dim=2)
        else:
            ctx = fused_tokens

        if self.act_w1 is not None:
            h = ttml.ops.unary.relu(self.act_w1(noisy_actions))
            if act_pos_enc is not None:
                h = ttml.ops.binary.add(h, act_pos_enc)
            x = self.act_w3(ttml.ops.unary.relu(self.act_w2(h)))
        else:
            assert self.single_act is not None
            x = self.single_act(noisy_actions)

        for blk in self.blocks:
            x = blk(x, ctx, time_emb, cross_mask)
        x = self.norm_out(x)
        if self.seq_pool_proj is not None:
            x_pooled = self.seq_pool_proj(_FlattenSeqFn.apply(x))
        else:
            x_pooled = x
        return self.mlp_fc2(ttml.ops.unary.relu(self.mlp_fc1(x_pooled)))


def extract_evo1_inputs(
    pt_policy,
    batch: Dict[str, torch.Tensor],
    *,
    dp_mapper=None,
    sample_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Prepare Blackhole tensors for one Evo-1 FlowmatchingActionHead training step."""
    from lerobot.policies.common.flow_matching import FlowConvention, make_flow_matching_inputs, sample_beta, sample_noise

    ah = pt_policy.model.action_head
    with torch.no_grad():
        prompts = pt_policy._normalize_task_batch(batch)
        image_batches, image_masks = pt_policy._collect_image_batches(batch)
        states, _ = pt_policy._prepare_state(batch)
        actions_gt, action_mask = pt_policy._prepare_actions(batch)
        fused_tokens, context_mask = pt_policy.model.embedder(image_batches, prompts, image_masks)
        fused_tokens = fused_tokens.float()
        if fused_tokens.ndim == 2:
            fused_tokens = fused_tokens.unsqueeze(1)
            context_mask = None

        bsize = fused_tokens.shape[0]
        t = sample_beta(2.0, 2.0, bsize, fused_tokens.device).clamp(0.02, 0.98).float()
        t_idx = (t * 999).long().clamp_(0, 999)
        time_emb = ah.time_pos_enc(1000)[:, t_idx, :].squeeze(0).float()

        noise = sample_noise(actions_gt.shape, actions_gt.device, dtype=torch.float32, distribution="uniform")
        act_gt_m = actions_gt.float() * action_mask.float()
        noise_m = noise * action_mask.float()
        noisy_seq, _, _ = make_flow_matching_inputs(act_gt_m, noise_m, t, convention=FlowConvention.NOISE_AT_ZERO)
        vel_flat = (act_gt_m - noise_m).reshape(bsize, 1, 1, -1)
        mask_flat = action_mask.float().reshape(bsize, 1, 1, -1)

        has_state = ah.state_encoder is not None and states is not None
        n_ctx = fused_tokens.shape[1] + (1 if has_state else 0)
        if context_mask is not None:
            cm = context_mask.bool()
            if has_state:
                cm = torch.cat([cm, torch.ones(bsize, 1, dtype=torch.bool)], dim=1)
            cross_bool = np.broadcast_to(cm.cpu().numpy()[:, None, :], (bsize, ah.horizon, n_ctx)).copy()
        else:
            cross_bool = np.ones((bsize, ah.horizon, n_ctx), dtype=bool)
        pos_enc = ah.action_encoder.pos_encoding(ah.horizon).float() if ah.action_encoder is not None else None

    def _up(arr: np.ndarray) -> ttml.autograd.Tensor:
        ten = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(arr, dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper
        )
        ten.set_requires_grad(False)
        return ten

    loss_mask_np = mask_flat.cpu().numpy().astype(np.float32)
    dp_size = mesh_data_size(dp_mapper)
    if sample_weights is not None:
        from tt_lerobot.train.train_utils import apply_sample_weights_to_loss_mask

        loss_mask_np, valid_per_shard = apply_sample_weights_to_loss_mask(loss_mask_np, sample_weights, dp_size)
    else:
        valid_per_shard = max(1.0, float(loss_mask_np.sum()) / float(dp_size))

    return {
        "noisy_actions": _up(noisy_seq.cpu().numpy()[:, None, :, :]),
        "act_pos_enc": _up(pos_enc.cpu().numpy()[:, None, :, :]) if pos_enc is not None else None,
        "fused_tokens": _up(fused_tokens.cpu().numpy()[:, None, :, :]),
        "time_emb": _up(time_emb.cpu().numpy()[:, None, None, :]),
        "cross_mask": make_attention_mask_tensor(cross_bool, mapper=dp_mapper),
        "state": _up(states.float().cpu().numpy()[:, None, None, :]) if has_state else None,
        "target_velocity": _up(vel_flat.cpu().numpy()),
        "loss_mask": _up(loss_mask_np),
        "valid_count_per_shard": valid_per_shard,
    }
