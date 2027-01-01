"""Native Blackhole ``ttml`` trainer & module for LeRobot's ``XVLAPolicy`` (Track 4B).

Ports ``lerobot.policies.xvla.soft_transformer.SoftPromptedTransformer`` (24L ViT-style
flow-matching action transformer with Pre-LN, MHSA, GELU-tanh MLP, positional embeddings,
soft-prompt hub, and domain-conditioned linear heads) onto Tenstorrent Blackhole ``ttml``:
  - **1:1 weight loading & lossless export** back to unmodified ``XVLAPolicy`` checkpoints
    (including direct reload into ``XVLAMegakernel`` on Blackhole!)
  - **Full LoRA (`ttml.modules.LoraModel`) & 4-chip FSDP (`ttml.fsdp.fully_shard`) support**
  - **Exact forward & backward gradient parity** against PyTorch CPU (`PCC >= 0.995`)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import ttml
import ttnn
from ttml.modules import AbstractModuleBase, LinearLayer, ModuleList, Parameter

from tt_lerobot.models.model_utils import get_linear_merged, mesh_data_size, read_param_any_topology
from tt_lerobot.ops.attention import make_attention_mask_tensor, vla_sdpa


@dataclass(frozen=True)
class XVLATTMLConfig:
    hidden_size: int = 768
    multi_modal_input_size: int = 768
    depth: int = 24
    num_heads: int = 16
    mlp_ratio: float = 4.0
    dim_action: int = 20
    dim_proprio: int = 20
    dim_time: int = 32
    len_soft_prompts: int = 32
    max_len_seq: int = 512
    chunk_size: int = 30
    use_hetero_proj: bool = False
    domain_id: int = 0
    real_action_dim: int = 20

    @classmethod
    def from_xvla_policy(cls, pt_policy, *, domain_id: int = 0) -> "XVLATTMLConfig":
        tr = pt_policy.model.transformer
        cfg = pt_policy.config
        real_dim = (
            int(cfg.action_feature.shape[-1])
            if getattr(cfg, "action_feature", None) is not None
            else int(pt_policy.model.dim_action)
        )
        return cls(
            hidden_size=int(tr.hidden_size),
            multi_modal_input_size=int(
                tr.vlm_proj.input_size if tr.use_hetero_proj else tr.vlm_proj.in_features
            ),
            depth=len(tr.blocks),
            num_heads=int(tr.blocks[0].attn.num_heads),
            mlp_ratio=float(tr.blocks[0].mlp.fc1.out_features) / float(tr.hidden_size),
            dim_action=int(tr.dim_action),
            dim_proprio=int(pt_policy.model.dim_proprio),
            dim_time=int(tr.dim_time),
            len_soft_prompts=int(tr.len_soft_prompts),
            max_len_seq=int(tr.pos_emb.shape[1]),
            chunk_size=int(pt_policy.model.chunk_size),
            use_hetero_proj=bool(tr.use_hetero_proj),
            domain_id=int(domain_id),
            real_action_dim=min(real_dim, int(tr.dim_action)),
        )


def _upload_param(tensor: ttml.autograd.Tensor, arr: np.ndarray) -> None:
    uploaded = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(arr, dtype=np.float32),
        ttnn.Layout.TILE,
        ttnn.DataType.BFLOAT16,
    )
    tensor.set_value(uploaded.get_value())


def _set_linear(layer: LinearLayer, weight: np.ndarray, bias: Optional[np.ndarray]) -> None:
    params = layer.parameters()
    w_key = next(k for k in params if k.endswith("weight"))
    _upload_param(params[w_key], weight[None, None, :, :])
    if bias is not None:
        b_key = next(k for k in params if k.endswith("bias"))
        _upload_param(params[b_key], bias[None, None, None, :])


def _load_domain_linear(layer: LinearLayer, dom_lin, domain_id: int) -> None:
    in_s, out_s = int(dom_lin.input_size), int(dom_lin.output_size)
    # DomainAwareLinear stores fc.weight[d] as flattened [in_s, out_s] (x @ W)
    w_io = dom_lin.fc.weight[domain_id].detach().float().cpu().numpy().reshape(in_s, out_s)
    b_o = dom_lin.bias.weight[domain_id].detach().float().cpu().numpy().reshape(out_s)
    _set_linear(layer, np.ascontiguousarray(w_io.T), b_o)


def _export_domain_linear(layer: Any, dom_lin, domain_id: int) -> None:
    in_s, out_s = int(dom_lin.input_size), int(dom_lin.output_size)
    w_oi, b_o = get_linear_merged(layer)
    w_io = np.ascontiguousarray(w_oi.T).reshape(in_s * out_s)
    with torch.no_grad():
        dom_lin.fc.weight[domain_id].copy_(torch.from_numpy(w_io).to(dtype=dom_lin.fc.weight.dtype))
        if b_o is not None:
            dom_lin.bias.weight[domain_id].copy_(torch.from_numpy(b_o).to(dtype=dom_lin.bias.weight.dtype))


class _AffineLayerNorm(AbstractModuleBase):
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


class _XVLATransformerBlock(AbstractModuleBase):
    """Exact mirror of ``xvla.soft_transformer.TransformerBlock`` (Pre-LN MHSA + GELU-tanh MLP)."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_hidden: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.norm1 = _AffineLayerNorm(hidden_size)
        self.qkv = LinearLayer(hidden_size, 3 * hidden_size, True)
        self.proj = LinearLayer(hidden_size, hidden_size, True)
        self.norm2 = _AffineLayerNorm(hidden_size)
        self.fc1 = LinearLayer(hidden_size, mlp_hidden, True)
        self.fc2 = LinearLayer(mlp_hidden, hidden_size, True)

    def forward(self, x: ttml.autograd.Tensor, full_mask: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        h = self.hidden_size
        qkv = self.qkv(self.norm1(x))
        q = ttml.ops.multi_head_utils.split_heads(ttml.ops.reshape.slice(qkv, 3, 0, h), self.num_heads)
        k = ttml.ops.multi_head_utils.split_heads(ttml.ops.reshape.slice(qkv, 3, h, 2 * h), self.num_heads)
        v = ttml.ops.multi_head_utils.split_heads(ttml.ops.reshape.slice(qkv, 3, 2 * h, 3 * h), self.num_heads)
        attn_out = self.proj(ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q, k, v, full_mask)))
        x = ttml.ops.binary.add(x, attn_out)
        mlp_h = ttml.ops.unary.gelu(self.fc1(self.norm2(x)), variant=ttnn.GeluVariant.Tanh)
        return ttml.ops.binary.add(x, self.fc2(mlp_h))

    def load_from_torch(self, blk) -> None:
        self.norm1.load_from_torch(blk.norm1)
        self.norm2.load_from_torch(blk.norm2)
        _set_linear(
            self.qkv,
            blk.attn.qkv.weight.detach().float().cpu().numpy(),
            blk.attn.qkv.bias.detach().float().cpu().numpy() if blk.attn.qkv.bias is not None else None,
        )
        _set_linear(
            self.proj,
            blk.attn.proj.weight.detach().float().cpu().numpy(),
            blk.attn.proj.bias.detach().float().cpu().numpy() if blk.attn.proj.bias is not None else None,
        )
        _set_linear(
            self.fc1,
            blk.mlp.fc1.weight.detach().float().cpu().numpy(),
            blk.mlp.fc1.bias.detach().float().cpu().numpy() if blk.mlp.fc1.bias is not None else None,
        )
        _set_linear(
            self.fc2,
            blk.mlp.fc2.weight.detach().float().cpu().numpy(),
            blk.mlp.fc2.bias.detach().float().cpu().numpy() if blk.mlp.fc2.bias is not None else None,
        )

    def export_to_torch(self, blk) -> None:
        self.norm1.export_to_torch(blk.norm1)
        self.norm2.export_to_torch(blk.norm2)
        for tt_l, pt_l in (
            (self.qkv, blk.attn.qkv),
            (self.proj, blk.attn.proj),
            (self.fc1, blk.mlp.fc1),
            (self.fc2, blk.mlp.fc2),
        ):
            w, b = get_linear_merged(tt_l)
            with torch.no_grad():
                pt_l.weight.copy_(torch.from_numpy(w).to(dtype=pt_l.weight.dtype))
                if b is not None and pt_l.bias is not None:
                    pt_l.bias.copy_(torch.from_numpy(b).to(dtype=pt_l.bias.dtype))


class XVLASoftTransformerTTML(AbstractModuleBase):
    """Native Blackhole ``ttml`` mirror of ``SoftPromptedTransformer`` for ``XVLAPolicy``."""

    def __init__(self, config: XVLATTMLConfig) -> None:
        super().__init__()
        self.config = config
        h = config.hidden_size
        mlp_h = int(round(h * config.mlp_ratio))
        act_in = config.dim_action + config.dim_proprio + config.dim_time

        self.action_encoder = LinearLayer(act_in, h, True)
        self.vlm_proj = LinearLayer(config.multi_modal_input_size, h, True)
        self.aux_visual_proj = LinearLayer(config.multi_modal_input_size, h, True)
        self.pos_emb = Parameter(
            ttml.autograd.Tensor.from_numpy(
                np.zeros((1, 1, config.max_len_seq, h), dtype=np.float32),
                ttnn.Layout.TILE,
                ttnn.DataType.BFLOAT16,
            )
        )
        self.soft_prompts = (
            Parameter(
                ttml.autograd.Tensor.from_numpy(
                    np.zeros((1, 1, config.len_soft_prompts, h), dtype=np.float32),
                    ttnn.Layout.TILE,
                    ttnn.DataType.BFLOAT16,
                )
            )
            if config.len_soft_prompts > 0
            else None
        )
        self.blocks = ModuleList([_XVLATransformerBlock(h, config.num_heads, mlp_h) for _ in range(config.depth)])
        self.norm = _AffineLayerNorm(h)
        self.action_decoder = LinearLayer(h, config.dim_action, True)

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    def load_from_xvla_policy(self, pt_policy) -> None:
        tr = pt_policy.model.transformer
        dom = self.config.domain_id
        _load_domain_linear(self.action_encoder, tr.action_encoder, dom)
        _load_domain_linear(self.action_decoder, tr.action_decoder, dom)
        if self.config.use_hetero_proj:
            _load_domain_linear(self.vlm_proj, tr.vlm_proj, dom)
            _load_domain_linear(self.aux_visual_proj, tr.aux_visual_proj, dom)
        else:
            _set_linear(
                self.vlm_proj,
                tr.vlm_proj.weight.detach().float().cpu().numpy(),
                tr.vlm_proj.bias.detach().float().cpu().numpy(),
            )
            _set_linear(
                self.aux_visual_proj,
                tr.aux_visual_proj.weight.detach().float().cpu().numpy(),
                tr.aux_visual_proj.bias.detach().float().cpu().numpy(),
            )
        _upload_param(self.pos_emb.tensor, tr.pos_emb.detach().float().cpu().numpy()[:, None, :, :])
        if self.soft_prompts is not None and hasattr(tr, "soft_prompt_hub"):
            sp = (
                tr.soft_prompt_hub.weight[dom]
                .detach()
                .float()
                .cpu()
                .numpy()
                .reshape(1, 1, self.config.len_soft_prompts, self.config.hidden_size)
            )
            _upload_param(self.soft_prompts.tensor, sp)
        for tt_blk, pt_blk in zip(self.blocks, tr.blocks, strict=True):
            tt_blk.load_from_torch(pt_blk)
        self.norm.load_from_torch(tr.norm)

    def export_to_xvla_policy(self, pt_policy) -> None:
        tr = pt_policy.model.transformer
        dom = self.config.domain_id
        _export_domain_linear(self.action_encoder, tr.action_encoder, dom)
        _export_domain_linear(self.action_decoder, tr.action_decoder, dom)
        if self.config.use_hetero_proj:
            _export_domain_linear(self.vlm_proj, tr.vlm_proj, dom)
            _export_domain_linear(self.aux_visual_proj, tr.aux_visual_proj, dom)
        else:
            for tt_l, pt_l in ((self.vlm_proj, tr.vlm_proj), (self.aux_visual_proj, tr.aux_visual_proj)):
                w, b = get_linear_merged(tt_l)
                with torch.no_grad():
                    pt_l.weight.copy_(torch.from_numpy(w).to(dtype=pt_l.weight.dtype))
                    if b is not None and pt_l.bias is not None:
                        pt_l.bias.copy_(torch.from_numpy(b).to(dtype=pt_l.bias.dtype))
        pe = read_param_any_topology(self.pos_emb.tensor).reshape(1, self.config.max_len_seq, self.config.hidden_size)
        with torch.no_grad():
            tr.pos_emb.copy_(torch.from_numpy(pe).to(dtype=tr.pos_emb.dtype))
        if self.soft_prompts is not None and hasattr(tr, "soft_prompt_hub"):
            sp = read_param_any_topology(self.soft_prompts.tensor).reshape(-1)
            with torch.no_grad():
                tr.soft_prompt_hub.weight[dom].copy_(torch.from_numpy(sp).to(dtype=tr.soft_prompt_hub.weight.dtype))
        for tt_blk, pt_blk in zip(self.blocks, tr.blocks, strict=True):
            tt_blk.export_to_torch(pt_blk)
        self.norm.export_to_torch(tr.norm)

    def forward(
        self,
        action_tokens: ttml.autograd.Tensor,
        vlm_features: ttml.autograd.Tensor,
        aux_visual_inputs: Optional[ttml.autograd.Tensor],
        full_mask: ttml.autograd.Tensor,
        *,
        num_actions: int,
    ) -> ttml.autograd.Tensor:
        """Forward pass returning predicted clean actions ``[B, 1, num_actions, dim_action]``."""
        x_act = self.action_encoder(action_tokens)
        x_vlm = self.vlm_proj(vlm_features)
        parts: List[ttml.autograd.Tensor] = [x_act, x_vlm]
        if aux_visual_inputs is not None and int(aux_visual_inputs.shape()[2]) > 0:
            parts.append(self.aux_visual_proj(aux_visual_inputs))
        x = ttml.ops.reshape.concat(parts, dim=2)
        seq_len = int(x.shape()[2])
        pos_slice = ttml.ops.reshape.slice(self.pos_emb.tensor, 2, 0, seq_len)
        x = ttml.ops.binary.add(x, pos_slice)

        if self.soft_prompts is not None:
            bs = int(x.shape()[0])
            sp = self.soft_prompts.tensor
            if bs > 1:
                sp = ttml.ops.reshape.concat([sp] * bs, dim=0)
            x = ttml.ops.reshape.concat([x, sp], dim=2)

        for blk in self.blocks:
            x = blk(x, full_mask)

        act_out = ttml.ops.reshape.slice(x, 2, 0, num_actions)
        return self.action_decoder(self.norm(act_out))


def extract_xvla_inputs(
    pt_policy,
    batch: Dict[str, torch.Tensor],
    *,
    t: Optional[torch.Tensor] = None,
    noise: Optional[torch.Tensor] = None,
    dp_mapper=None,
    sample_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Prepare Blackhole tensors for one X-VLA training step (frozen Florence-2 VLM + noisy action tokens)."""
    from lerobot.policies.xvla.soft_transformer import timestep_embedding
    from lerobot.utils.constants import ACTION, OBS_LANGUAGE_TOKENS

    m = pt_policy.model
    with torch.no_grad():
        image_input, image_mask = pt_policy._prepare_images(batch)
        bsize = image_input.shape[0]
        device = image_input.device
        input_ids = batch.get(OBS_LANGUAGE_TOKENS)
        if input_ids is None:
            input_ids = torch.zeros((bsize, 1), dtype=torch.long, device=device)
        proprio = pt_policy._prepare_state(batch, bsize, device).float()
        action_raw = batch[ACTION].float()
        if action_raw.shape[-1] < m.dim_action:
            pad = action_raw.new_zeros(*action_raw.shape[:-1], m.dim_action - action_raw.shape[-1])
            action = torch.cat([action_raw, pad], dim=-1)
        else:
            action = action_raw[..., : m.dim_action]

        enc = m.forward_vlm(input_ids, image_input.to(dtype=m.config.dtype), image_mask)
        vlm_feats = enc["vlm_features"].float()
        aux_feats = enc["aux_visual_inputs"].float()

        if t is None:
            t = (torch.rand(1, dtype=torch.float32) + torch.arange(bsize, dtype=torch.float32) / bsize) % (1.0 - 1e-5)
        else:
            t = t.float()
        if noise is None:
            noise = torch.randn_like(action)
        action_noisy = noise * t.view(-1, 1, 1) + action * (1.0 - t).view(-1, 1, 1)
        proprio_m, action_noisy_m = m.action_space.preprocess(proprio, action_noisy)

        num_actions = action_noisy_m.shape[1]
        time_emb = timestep_embedding(t, m.transformer.dim_time)
        time_tokens = time_emb.unsqueeze(1).expand(bsize, num_actions, m.transformer.dim_time)
        proprio_tokens = proprio_m.unsqueeze(1).expand(bsize, num_actions, proprio_m.shape[-1])
        act_tokens = torch.cat([action_noisy_m, proprio_tokens, time_tokens], dim=-1)

        total_seq = num_actions + vlm_feats.shape[1] + aux_feats.shape[1] + m.transformer.len_soft_prompts
        full_mask_bool = np.ones((bsize, total_seq, total_seq), dtype=bool)

        real_dim = (
            int(pt_policy.config.action_feature.shape[-1])
            if getattr(pt_policy.config, "action_feature", None) is not None
            else m.dim_action
        )
        loss_mask_np = np.zeros((bsize, 1, num_actions, m.dim_action), dtype=np.float32)
        loss_mask_np[:, :, :, : min(real_dim, m.dim_action)] = 1.0
        if "action_is_pad" in batch:
            valid = (~torch.as_tensor(batch["action_is_pad"], dtype=torch.bool)).cpu().numpy().astype(np.float32)
            loss_mask_np *= valid[:, None, :, None]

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

    aux_tt = _upload(aux_feats.cpu().numpy()[:, None, :, :]) if aux_feats.shape[1] > 0 else None
    return {
        "action_tokens": _upload(act_tokens.cpu().numpy()[:, None, :, :]),
        "vlm_features": _upload(vlm_feats.cpu().numpy()[:, None, :, :]),
        "aux_visual_inputs": aux_tt,
        "full_mask": make_attention_mask_tensor(full_mask_bool, mapper=dp_mapper),
        "target_action": _upload(action.cpu().numpy()[:, None, :, :]),
        "loss_mask": _upload(loss_mask_np),
        "valid_count_per_shard": valid_per_shard,
        "num_actions": num_actions,
    }
