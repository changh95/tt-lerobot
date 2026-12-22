"""Native Blackhole ``ttml`` backend for LeRobot's ``SARMRewardModel`` (TSR-3).

Ports BOTH 6-layer causal Transformers in ``SARMRewardModel`` (``StageTransformer`` and
``SubtaskTransformer``: input projections, ``first_pos`` bias, N-layer post-LN causal
``TransformerEncoder`` with padding mask, stream-fusion ``LayerNorm -> Linear -> ReLU``,
and sparse/dense output heads) to Tenstorrent Blackhole ``ttml`` for:
  - **Blackhole training** (``tt-lerobot-train --reward_model.type=sarm``) with exact
    cross-entropy stage loss + MSE tau loss and 75%/25% teacher forcing
  - **Blackhole inference** (``attach_tt_sarm(model)`` / ``tt-lerobot-score --model_type sarm``)
  - **1:1 lossless checkpoint export** back to standard ``SARMRewardModel`` safetensors
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import ttml
import ttnn
from ttml.autograd import Function, FunctionContext
from ttml.modules import AbstractModuleBase, LinearLayer, ModuleList, Parameter

from tt_lerobot.models.model_utils import get_linear_merged, read_param_any_topology
from tt_lerobot.ops.attention import make_attention_mask_tensor, vla_sdpa
from tt_lerobot.ops.losses import masked_mse_loss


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


class _LayerNorm(AbstractModuleBase):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = Parameter(
            ttml.autograd.Tensor.from_numpy(np.ones((1, 1, 1, dim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        )
        self.bias = Parameter(
            ttml.autograd.Tensor.from_numpy(np.zeros((1, 1, 1, dim), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        )

    def forward(self, x: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        return ttml.ops.layernorm.layernorm(x, self.weight.tensor, self.bias.tensor)

    def load_from_torch(self, ln: torch.nn.LayerNorm) -> None:
        _upload_param(self.weight.tensor, ln.weight.detach().float().cpu().numpy()[None, None, None, :])
        _upload_param(self.bias.tensor, ln.bias.detach().float().cpu().numpy()[None, None, None, :])

    def export_to_torch(self, ln: torch.nn.LayerNorm) -> None:
        w = read_param_any_topology(self.weight.tensor)[0, 0, 0]
        b = read_param_any_topology(self.bias.tensor)[0, 0, 0]
        with torch.no_grad():
            ln.weight.copy_(torch.from_numpy(w).to(dtype=ln.weight.dtype))
            ln.bias.copy_(torch.from_numpy(b).to(dtype=ln.bias.dtype))


class _SigmoidFunction(Function):
    """Exact differentiable ``sigmoid(x)`` on Blackhole ``ttnn``."""

    @staticmethod
    def forward(ctx: FunctionContext, x: ttml.autograd.Tensor):
        s = ttnn.sigmoid(x.get_value())
        ctx.save_for_backward(s)
        return s

    @staticmethod
    def backward(ctx: FunctionContext, grad_output: ttnn.Tensor):
        (s,) = ctx.saved_tensors
        one_m_s = ttnn.subtract(1.0, s)
        return ttnn.multiply(grad_output, ttnn.multiply(s, one_m_s))


class _StreamFusePermute(Function):
    """Differentiably reshape ``[B, 1, S*T, D]`` (stream-major) -> ``[B, 1, T, S*D]`` (time-major)."""

    @staticmethod
    def forward(ctx: FunctionContext, x: ttml.autograd.Tensor, n_streams: int, t_len: int):
        xv = x.get_value()
        b, _, st, d = [int(v) for v in xv.shape]
        ctx.meta = (b, n_streams, t_len, d)
        rm = ttnn.to_layout(xv, ttnn.ROW_MAJOR_LAYOUT)
        r = ttnn.reshape(rm, (b, n_streams, t_len, d))
        p = ttnn.permute(r, (0, 2, 1, 3))
        out = ttnn.reshape(p, (b, 1, t_len, n_streams * d))
        return ttnn.to_layout(out, ttnn.TILE_LAYOUT)

    @staticmethod
    def backward(ctx: FunctionContext, grad_output: ttnn.Tensor):
        b, n_streams, t_len, d = ctx.meta
        rm = ttnn.to_layout(grad_output, ttnn.ROW_MAJOR_LAYOUT)
        r = ttnn.reshape(rm, (b, t_len, n_streams, d))
        p = ttnn.permute(r, (0, 2, 1, 3))
        back = ttnn.reshape(p, (b, 1, n_streams * t_len, d))
        return ttnn.to_layout(back, ttnn.TILE_LAYOUT)


class _AddFirstPos(Function):
    """Differentiably add ``first_pos [1, 1, 1, D]`` to frame 0 of the first ``n_cams`` visual streams."""

    @staticmethod
    def forward(ctx: FunctionContext, x: ttml.autograd.Tensor, first_pos: ttml.autograd.Tensor, n_cams: int, t_len: int):
        xv = x.get_value()
        fpv = first_pos.get_value()
        b, _, st, d = [int(v) for v in xv.shape]
        ctx.meta = (b, st, d, n_cams, t_len)
        x_pt = ttnn.to_torch(xv).float()
        fp_pt = ttnn.to_torch(fpv).float().reshape(1, 1, d)
        out = x_pt.clone()
        for c in range(n_cams):
            out[:, 0, c * t_len, :] = out[:, 0, c * t_len, :] + fp_pt[:, 0, :]
        return ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(out.numpy(), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        ).get_value()

    @staticmethod
    def backward(ctx: FunctionContext, grad_output: ttnn.Tensor):
        b, st, d, n_cams, t_len = ctx.meta
        g_pt = ttnn.to_torch(grad_output).float()
        g_fp = torch.zeros((1, 1, 1, d), dtype=torch.float32)
        for c in range(n_cams):
            g_fp[0, 0, 0, :] += g_pt[:, 0, c * t_len, :].sum(dim=0)
        g_fp_tt = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(g_fp.numpy(), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
        ).get_value()
        return grad_output, g_fp_tt


class _PostLNEncoderLayer(AbstractModuleBase):
    """Exact mirror of ``nn.TransformerEncoderLayer(d_model, n_heads, 4*d_model, batch_first=True)`` (post-LN, ReLU)."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.qkv_proj = LinearLayer(d_model, 3 * d_model, True)
        self.out_proj = LinearLayer(d_model, d_model, True)
        self.norm1 = _LayerNorm(d_model)
        self.linear1 = LinearLayer(d_model, 4 * d_model, True)
        self.linear2 = LinearLayer(4 * d_model, d_model, True)
        self.norm2 = _LayerNorm(d_model)

    def forward(self, x: ttml.autograd.Tensor, attn_mask: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        d = self.d_model
        qkv = self.qkv_proj(x)
        q = ttml.ops.multi_head_utils.split_heads(ttml.ops.reshape.slice(qkv, 3, 0, d), self.n_heads)
        k = ttml.ops.multi_head_utils.split_heads(ttml.ops.reshape.slice(qkv, 3, d, 2 * d), self.n_heads)
        v = ttml.ops.multi_head_utils.split_heads(ttml.ops.reshape.slice(qkv, 3, 2 * d, 3 * d), self.n_heads)
        attn = self.out_proj(ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q, k, v, attn_mask)))
        x = self.norm1(ttml.ops.binary.add(x, attn))
        ff = self.linear2(ttml.ops.unary.relu(self.linear1(x)))
        return self.norm2(ttml.ops.binary.add(x, ff))

    def load_from_torch(self, layer: torch.nn.TransformerEncoderLayer) -> None:
        _set_linear(self.qkv_proj, layer.self_attn.in_proj_weight.detach().float().cpu().numpy(), layer.self_attn.in_proj_bias.detach().float().cpu().numpy())
        _set_linear(self.out_proj, layer.self_attn.out_proj.weight.detach().float().cpu().numpy(), layer.self_attn.out_proj.bias.detach().float().cpu().numpy())
        self.norm1.load_from_torch(layer.norm1)
        _set_linear(self.linear1, layer.linear1.weight.detach().float().cpu().numpy(), layer.linear1.bias.detach().float().cpu().numpy())
        _set_linear(self.linear2, layer.linear2.weight.detach().float().cpu().numpy(), layer.linear2.bias.detach().float().cpu().numpy())
        self.norm2.load_from_torch(layer.norm2)

    def export_to_torch(self, layer: torch.nn.TransformerEncoderLayer) -> None:
        w_qkv, b_qkv = get_linear_merged(self.qkv_proj)
        w_o, b_o = get_linear_merged(self.out_proj)
        w1, b1 = get_linear_merged(self.linear1)
        w2, b2 = get_linear_merged(self.linear2)
        with torch.no_grad():
            layer.self_attn.in_proj_weight.copy_(torch.from_numpy(w_qkv).to(dtype=layer.self_attn.in_proj_weight.dtype))
            layer.self_attn.in_proj_bias.copy_(torch.from_numpy(b_qkv).to(dtype=layer.self_attn.in_proj_bias.dtype))
            layer.self_attn.out_proj.weight.copy_(torch.from_numpy(w_o).to(dtype=layer.self_attn.out_proj.weight.dtype))
            layer.self_attn.out_proj.bias.copy_(torch.from_numpy(b_o).to(dtype=layer.self_attn.out_proj.bias.dtype))
            layer.linear1.weight.copy_(torch.from_numpy(w1).to(dtype=layer.linear1.weight.dtype))
            layer.linear1.bias.copy_(torch.from_numpy(b1).to(dtype=layer.linear1.bias.dtype))
            layer.linear2.weight.copy_(torch.from_numpy(w2).to(dtype=layer.linear2.weight.dtype))
            layer.linear2.bias.copy_(torch.from_numpy(b2).to(dtype=layer.linear2.bias.dtype))
        self.norm1.export_to_torch(layer.norm1)
        self.norm2.export_to_torch(layer.norm2)


class _SARMTransformerTTML(AbstractModuleBase):
    """Shared Blackhole ``ttml`` mirror for both ``StageTransformer`` and ``SubtaskTransformer``."""

    def __init__(
        self,
        *,
        d_model: int,
        vis_emb_dim: int,
        text_emb_dim: int,
        state_dim: int,
        n_layers: int,
        n_heads: int,
        num_cameras: int,
        has_stage_stream: bool,
        out_sparse: int,
        out_dense: int,
        apply_sigmoid: bool,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_cameras = num_cameras
        self.has_stage_stream = has_stage_stream
        self.n_streams = num_cameras + (3 if has_stage_stream else 2)
        self.apply_sigmoid = apply_sigmoid

        self.visual_proj = LinearLayer(vis_emb_dim, d_model, True)
        self.lang_proj = LinearLayer(text_emb_dim, d_model, True)
        self.state_proj = LinearLayer(state_dim, d_model, True)
        self.first_pos = Parameter(
            ttml.autograd.Tensor.from_numpy(np.zeros((1, 1, 1, d_model), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        )
        self.layers = ModuleList([_PostLNEncoderLayer(d_model, n_heads) for _ in range(n_layers)])
        fused_in = d_model * self.n_streams
        self.fusion_ln = _LayerNorm(fused_in)
        self.fusion_linear = LinearLayer(fused_in, d_model, True)
        self.head_sparse = LinearLayer(d_model, out_sparse, True)
        self.head_dense = LinearLayer(d_model, out_dense, True)

    def load_from_torch(self, pt_mod) -> None:
        _set_linear(self.visual_proj, pt_mod.visual_proj.weight.detach().float().cpu().numpy(), pt_mod.visual_proj.bias.detach().float().cpu().numpy())
        _set_linear(self.lang_proj, pt_mod.lang_proj.weight.detach().float().cpu().numpy(), pt_mod.lang_proj.bias.detach().float().cpu().numpy())
        _set_linear(self.state_proj, pt_mod.state_proj.weight.detach().float().cpu().numpy(), pt_mod.state_proj.bias.detach().float().cpu().numpy())
        _upload_param(self.first_pos.tensor, pt_mod.first_pos.detach().float().cpu().numpy().reshape(1, 1, 1, self.d_model))
        for tt_l, pt_l in zip(self.layers, pt_mod.transformer.layers, strict=True):
            tt_l.load_from_torch(pt_l)
        self.fusion_ln.load_from_torch(pt_mod.fusion_backbone[0])
        _set_linear(self.fusion_linear, pt_mod.fusion_backbone[1].weight.detach().float().cpu().numpy(), pt_mod.fusion_backbone[1].bias.detach().float().cpu().numpy())
        _set_linear(self.head_sparse, pt_mod.heads["sparse"].weight.detach().float().cpu().numpy(), pt_mod.heads["sparse"].bias.detach().float().cpu().numpy())
        _set_linear(self.head_dense, pt_mod.heads["dense"].weight.detach().float().cpu().numpy(), pt_mod.heads["dense"].bias.detach().float().cpu().numpy())

    def export_to_torch(self, pt_mod) -> None:
        def _copy(lin_tt: LinearLayer, lin_pt: torch.nn.Linear) -> None:
            w, b = get_linear_merged(lin_tt)
            with torch.no_grad():
                lin_pt.weight.copy_(torch.from_numpy(w).to(dtype=lin_pt.weight.dtype))
                if b is not None and lin_pt.bias is not None:
                    lin_pt.bias.copy_(torch.from_numpy(b).to(dtype=lin_pt.bias.dtype))

        _copy(self.visual_proj, pt_mod.visual_proj)
        _copy(self.lang_proj, pt_mod.lang_proj)
        _copy(self.state_proj, pt_mod.state_proj)
        fp = read_param_any_topology(self.first_pos.tensor).reshape(1, self.d_model)
        with torch.no_grad():
            pt_mod.first_pos.copy_(torch.from_numpy(fp).to(dtype=pt_mod.first_pos.dtype))
        for tt_l, pt_l in zip(self.layers, pt_mod.transformer.layers, strict=True):
            tt_l.export_to_torch(pt_l)
        self.fusion_ln.export_to_torch(pt_mod.fusion_backbone[0])
        _copy(self.fusion_linear, pt_mod.fusion_backbone[1])
        _copy(self.head_sparse, pt_mod.heads["sparse"])
        _copy(self.head_dense, pt_mod.heads["dense"])

    def forward(
        self,
        vis_flat: ttml.autograd.Tensor,  # [B, 1, N*T, vis_emb_dim]
        lang_seq: ttml.autograd.Tensor,  # [B, 1, T, text_emb_dim]
        state_seq: ttml.autograd.Tensor,  # [B, 1, T, state_dim]
        attn_mask: ttml.autograd.Tensor,  # [B, 1, S*T, S*T]
        *,
        t_len: int,
        scheme: str = "sparse",
        stage_emb: Optional[ttml.autograd.Tensor] = None,  # [B, 1, T, d_model]
    ) -> ttml.autograd.Tensor:
        parts = [self.visual_proj(vis_flat), self.lang_proj(lang_seq), self.state_proj(state_seq)]
        if self.has_stage_stream:
            assert stage_emb is not None
            parts.append(stage_emb)
        x = ttml.ops.reshape.concat(parts, 2)  # [B, 1, S*T, D]
        x = _AddFirstPos.apply(x, self.first_pos.tensor, self.num_cameras, t_len)
        for layer in self.layers:
            x = layer(x, attn_mask)
        h_fused_in = _StreamFusePermute.apply(x, self.n_streams, t_len)  # [B, 1, T, S*D]
        fused = ttml.ops.unary.relu(self.fusion_linear(self.fusion_ln(h_fused_in)))
        out = self.head_sparse(fused) if scheme == "sparse" else self.head_dense(fused)
        if self.apply_sigmoid:
            out = _SigmoidFunction.apply(out)
        return out


class SARMTTML(AbstractModuleBase):
    """Complete Blackhole ``ttml`` mirror of ``SARMRewardModel`` (``stage_model`` + ``subtask_model``)."""

    def __init__(self, pt_sarm) -> None:
        super().__init__()
        sm = pt_sarm.stage_model
        cfg = pt_sarm.config
        n_layers = len(sm.transformer.layers)
        n_heads = int(sm.transformer.layers[0].self_attn.num_heads)
        self.d_model = int(sm.d_model)
        self.num_cameras = int(sm.num_cameras)
        self.num_sparse = int(sm.heads["sparse"].out_features)
        self.num_dense = int(sm.heads["dense"].out_features)
        self.max_state_dim = int(cfg.max_state_dim)
        self.stage_model = _SARMTransformerTTML(
            d_model=self.d_model,
            vis_emb_dim=int(sm.visual_proj.in_features),
            text_emb_dim=int(sm.lang_proj.in_features),
            state_dim=int(sm.state_proj.in_features),
            n_layers=n_layers,
            n_heads=n_heads,
            num_cameras=self.num_cameras,
            has_stage_stream=False,
            out_sparse=self.num_sparse,
            out_dense=self.num_dense,
            apply_sigmoid=False,
        )
        self.subtask_model = _SARMTransformerTTML(
            d_model=self.d_model,
            vis_emb_dim=int(sm.visual_proj.in_features),
            text_emb_dim=int(sm.lang_proj.in_features),
            state_dim=int(sm.state_proj.in_features),
            n_layers=n_layers,
            n_heads=n_heads,
            num_cameras=self.num_cameras,
            has_stage_stream=True,
            out_sparse=1,
            out_dense=1,
            apply_sigmoid=True,
        )

    def load_from_sarm_model(self, pt_sarm) -> None:
        self.stage_model.load_from_torch(pt_sarm.stage_model)
        self.subtask_model.load_from_torch(pt_sarm.subtask_model)

    def export_to_sarm_model(self, pt_sarm) -> None:
        self.stage_model.export_to_torch(pt_sarm.stage_model)
        self.subtask_model.export_to_torch(pt_sarm.subtask_model)

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}


def _build_sarm_causal_pad_mask(lengths: np.ndarray, n_streams: int, t_len: int, dp_mapper=None) -> ttml.autograd.Tensor:
    bsize = int(lengths.shape[0])
    L = n_streams * t_len
    valid_t = np.arange(t_len)[None, :] < lengths[:, None]  # [B, T]
    valid_keys = np.broadcast_to(valid_t[:, None, :], (bsize, n_streams, t_len)).reshape(bsize, L)
    causal = np.tril(np.ones((L, L), dtype=bool))[None, :, :]  # [1, L, L]
    att_bool = causal & valid_keys[:, None, :]
    # Ensure every row has at least 1 unmasked key (position 0) to prevent NaN softmax on padded query rows
    att_bool[:, :, 0] = True
    return make_attention_mask_tensor(att_bool.copy(), mapper=dp_mapper)


def _pad_stage_onehot_np(onehot: np.ndarray, d_model: int) -> np.ndarray:
    """[B, T, C] -> [B, 1, T, d_model] matching ``SubtaskTransformer._stage_to_dmodel``."""
    b, t, c = onehot.shape
    if c == d_model:
        out = onehot
    elif d_model > c:
        out = np.concatenate([onehot, np.zeros((b, t, d_model - c), dtype=np.float32)], axis=-1)
    else:
        out = onehot[..., :d_model]
    return np.ascontiguousarray(out[:, None, :, :], dtype=np.float32)


def sarm_train_step_ttml(
    tt_sarm: SARMTTML,
    pt_sarm,
    batch: Dict[str, torch.Tensor],
    *,
    dp_mapper=None,
    scheme: str = "sparse",
    use_gt_stage: Optional[bool] = None,
) -> Tuple[ttml.autograd.Tensor, Dict[str, float]]:
    """Run one SARM forward + CE stage loss + MSE tau loss on Blackhole ``ttml``."""
    from lerobot.rewards.sarm.sarm_utils import pad_state_to_max_dim
    from lerobot.utils.constants import OBS_STR

    obs = batch.get(OBS_STR, batch)
    vis = obs["video_features"].float()  # [B, T, vis_dim]
    txt = obs["text_features"].float()  # [B, E] or [B, T, E]
    bsize, t_len = vis.shape[:2]
    state = obs.get("state_features")
    if state is None:
        state = torch.zeros((bsize, t_len, tt_sarm.max_state_dim), dtype=torch.float32)
    else:
        state = pad_state_to_max_dim(state.float(), tt_sarm.max_state_dim)
    lengths = obs.get("lengths")
    lengths_np = lengths.cpu().numpy().astype(np.int64) if lengths is not None else np.full((bsize,), t_len, dtype=np.int64)

    if txt.ndim == 2:
        txt_seq = txt[:, None, :].expand(bsize, t_len, -1)
    else:
        txt_seq = txt

    def _up(arr: np.ndarray) -> ttml.autograd.Tensor:
        return ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(arr, dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper
        )

    vis_tt = _up(vis.cpu().numpy()[:, None, :, :])
    txt_tt = _up(txt_seq.cpu().numpy()[:, None, :, :])
    state_tt = _up(state.cpu().numpy()[:, None, :, :])
    mask_stage = _build_sarm_causal_pad_mask(lengths_np, tt_sarm.stage_model.n_streams, t_len, dp_mapper)
    mask_sub = _build_sarm_causal_pad_mask(lengths_np, tt_sarm.subtask_model.n_streams, t_len, dp_mapper)

    stage_logits = tt_sarm.stage_model(vis_tt, txt_tt, state_tt, mask_stage, t_len=t_len, scheme=scheme)

    targets = obs.get(f"{scheme}_targets")
    if targets is None:
        targets = obs["targets"]
    targets_np = targets.float().cpu().numpy()  # [B, T]
    num_classes = tt_sarm.num_sparse if scheme == "sparse" else tt_sarm.num_dense
    gt_stage_np = np.clip(np.floor(targets_np).astype(np.int64), 0, num_classes - 1)  # [B, T]
    gt_tau_np = np.mod(targets_np, 1.0).astype(np.float32)  # [B, T]

    tf_gt = (random.random() < float(pt_sarm.gt_stage_ratio)) if use_gt_stage is None else bool(use_gt_stage)
    if tf_gt:
        stage_idx_np = gt_stage_np
    else:
        mesh = ttml.maybe_mesh()
        if dp_mapper is not None and mesh is not None and mesh.num_devices() > 1:
            dev = ttml.autograd.AutoContext.get_instance().get_device()
            comp = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0)
            sl_np = stage_logits.to_numpy(ttnn.DataType.FLOAT32, composer=comp)[:, 0, :, :]
        else:
            sl_np = stage_logits.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :]
        stage_idx_np = np.argmax(sl_np, axis=-1)

    onehot = np.eye(num_classes, dtype=np.float32)[stage_idx_np]  # [B, T, C]
    stage_emb_tt = _up(_pad_stage_onehot_np(onehot, tt_sarm.d_model))

    tau_pred = tt_sarm.subtask_model(
        vis_tt, txt_tt, state_tt, mask_sub, t_len=t_len, scheme=scheme, stage_emb=stage_emb_tt
    )  # [B, 1, T, 1]

    gt_stage_u32 = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(gt_stage_np.astype(np.uint32)), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, dp_mapper
    )
    stage_loss = ttml.ops.loss.cross_entropy_loss(stage_logits, gt_stage_u32, ttml.ops.ReduceType.MEAN)

    gt_tau_tt = _up(gt_tau_np[:, None, :, None])
    ones_mask = _up(np.ones((bsize, 1, t_len, 1), dtype=np.float32))
    dp_size = int(ttml.mesh().shape[1]) if (dp_mapper is not None and ttml.maybe_mesh() is not None) else 1
    subtask_loss = masked_mse_loss(tau_pred, gt_tau_tt, ones_mask, valid_count=float(bsize * t_len) / float(dp_size))
    total = ttml.ops.binary.add(stage_loss, subtask_loss)
    return total, {"stage_loss_t": stage_loss, "subtask_loss_t": subtask_loss}


class TTSARMInferenceEngine:
    """Drop-in Blackhole ``ttml`` inference engine for unmodified ``SARMRewardModel``."""

    def __init__(self, pt_sarm) -> None:
        self.pt_sarm = pt_sarm
        self.tt_sarm = SARMTTML(pt_sarm)
        self.tt_sarm.load_from_sarm_model(pt_sarm)
        self.tt_sarm.eval()

    @torch.no_grad()
    def stage_forward(self, img_seq, lang_emb, state, lengths, scheme="sparse"):
        b, n, t, _ = img_seq.shape
        vis_flat = img_seq.reshape(b, n * t, -1).float().cpu().numpy()[:, None, :, :]
        txt_seq = (lang_emb[:, None, :].expand(b, t, -1) if lang_emb.ndim == 2 else lang_emb).float().cpu().numpy()[:, None, :, :]
        st_np = state.float().cpu().numpy()[:, None, :, :]
        mask = _build_sarm_causal_pad_mask(lengths.cpu().numpy().astype(np.int64), self.tt_sarm.stage_model.n_streams, t)
        with ttml.common.utils.no_grad():
            out = self.tt_sarm.stage_model(
                ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(vis_flat), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(txt_seq), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(st_np), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                mask,
                t_len=t,
                scheme=scheme,
            )
        return torch.from_numpy(np.array(out.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :], copy=True)).to(device=img_seq.device)

    @torch.no_grad()
    def subtask_forward(self, img_seq, lang_emb, state, lengths, stage_prior, scheme="sparse"):
        b, n, t, _ = img_seq.shape
        vis_flat = img_seq.reshape(b, n * t, -1).float().cpu().numpy()[:, None, :, :]
        txt_seq = (lang_emb[:, None, :].expand(b, t, -1) if lang_emb.ndim == 2 else lang_emb).float().cpu().numpy()[:, None, :, :]
        st_np = state.float().cpu().numpy()[:, None, :, :]
        sp_np = _pad_stage_onehot_np(stage_prior[:, 0, :, :].float().cpu().numpy(), self.tt_sarm.d_model)
        mask = _build_sarm_causal_pad_mask(lengths.cpu().numpy().astype(np.int64), self.tt_sarm.subtask_model.n_streams, t)
        with ttml.common.utils.no_grad():
            out = self.tt_sarm.subtask_model(
                ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(vis_flat), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(txt_seq), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(st_np), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                mask,
                t_len=t,
                scheme=scheme,
                stage_emb=ttml.autograd.Tensor.from_numpy(sp_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
            )
        return torch.from_numpy(np.array(out.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, 0], copy=True)).to(device=img_seq.device)


def attach_tt_sarm(pt_sarm) -> TTSARMInferenceEngine:
    """Attach Blackhole ``ttml`` inference directly onto an unmodified ``SARMRewardModel``."""
    eng = TTSARMInferenceEngine(pt_sarm)
    pt_sarm.stage_model.forward = eng.stage_forward
    pt_sarm.subtask_model.forward = eng.subtask_forward
    pt_sarm._tt_sarm_engine = eng
    return eng
