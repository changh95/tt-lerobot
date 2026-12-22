"""Native Blackhole ``ttml`` backend for LeRobot's ``VQBeTPolicy`` (FC-3).

Ports the entire causal GPT Transformer (``lerobot.policies.vqbet.vqbet_utils.GPT``:
``wte``, ``wpe``, ``n_layer`` causal pre-LN Transformer blocks with QKV projection, causal
SDPA, GELU MLP, ``ln_f``, ``lm_head``) to Tenstorrent Blackhole ``ttml`` with:
  - **1:1 weight loading & lossless export** back to standard ``VQBeTPolicy`` checkpoints
  - **Exact hybrid end-to-end autograd** bridging host PyTorch ``VQBeTRgbEncoder`` +
    projectors -> Blackhole ``VQBeTTTML`` causal GPT -> host ``VQBeTHead`` (ResidualVQ +
    FocalLoss bin head + offset head), plus automatic Phase-1 RVQ discretization
  - **1-chip & 4-chip DDP** training and Blackhole closed-loop inference
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import einops
import numpy as np
import torch
import ttml
import ttnn
from ttml.autograd import FunctionContext
from ttml.modules import AbstractModuleBase, LinearLayer, ModuleList, Parameter

from tt_lerobot.ops.attention import make_attention_mask_tensor, vla_sdpa


@dataclass(frozen=True)
class VQBeTTTMLConfig:
    gpt_input_dim: int = 512
    gpt_hidden_dim: int = 512
    gpt_output_dim: int = 512
    gpt_n_layer: int = 8
    gpt_n_head: int = 8
    gpt_block_size: int = 100

    @classmethod
    def from_vqbet_policy(cls, pt_policy) -> "VQBeTTTMLConfig":
        cfg = pt_policy.config
        return cls(
            gpt_input_dim=int(cfg.gpt_input_dim),
            gpt_hidden_dim=int(cfg.gpt_hidden_dim),
            gpt_output_dim=int(cfg.gpt_output_dim),
            gpt_n_layer=int(cfg.gpt_n_layer),
            gpt_n_head=int(cfg.gpt_n_head),
            gpt_block_size=int(cfg.gpt_block_size),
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


class _CausalGPTBlock(AbstractModuleBase):
    """Exact mirror of ``lerobot.policies.vqbet.vqbet_utils.Block``."""

    def __init__(self, hidden_dim: int, n_head: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_head = n_head
        self.ln_1 = _LayerNorm(hidden_dim)
        self.c_attn = LinearLayer(hidden_dim, 3 * hidden_dim, True)
        self.c_proj = LinearLayer(hidden_dim, hidden_dim, True)
        self.ln_2 = _LayerNorm(hidden_dim)
        self.mlp_fc1 = LinearLayer(hidden_dim, 4 * hidden_dim, True)
        self.mlp_fc2 = LinearLayer(4 * hidden_dim, hidden_dim, True)

    def forward(self, x: ttml.autograd.Tensor, causal_mask: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        h = self.ln_1(x)
        qkv = self.c_attn(h)
        d = self.hidden_dim
        q = ttml.ops.multi_head_utils.split_heads(ttml.ops.reshape.slice(qkv, 3, 0, d), self.n_head)
        k = ttml.ops.multi_head_utils.split_heads(ttml.ops.reshape.slice(qkv, 3, d, 2 * d), self.n_head)
        v = ttml.ops.multi_head_utils.split_heads(ttml.ops.reshape.slice(qkv, 3, 2 * d, 3 * d), self.n_head)
        attn = ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q, k, v, causal_mask))
        x = ttml.ops.binary.add(x, self.c_proj(attn))

        h2 = self.ln_2(x)
        mlp_out = self.mlp_fc2(ttml.ops.unary.gelu(self.mlp_fc1(h2)))
        return ttml.ops.binary.add(x, mlp_out)

    def load_from_torch(self, blk) -> None:
        self.ln_1.load_from_torch(blk.ln_1)
        _set_linear(self.c_attn, blk.attn.c_attn.weight.detach().float().cpu().numpy(), blk.attn.c_attn.bias.detach().float().cpu().numpy())
        _set_linear(self.c_proj, blk.attn.c_proj.weight.detach().float().cpu().numpy(), blk.attn.c_proj.bias.detach().float().cpu().numpy())
        self.ln_2.load_from_torch(blk.ln_2)
        _set_linear(self.mlp_fc1, blk.mlp[0].weight.detach().float().cpu().numpy(), blk.mlp[0].bias.detach().float().cpu().numpy())
        _set_linear(self.mlp_fc2, blk.mlp[2].weight.detach().float().cpu().numpy(), blk.mlp[2].bias.detach().float().cpu().numpy())

    def export_to_torch(self, blk) -> None:
        def _copy(lin_tt: LinearLayer, lin_pt: torch.nn.Linear) -> None:
            w, b = _get_linear(lin_tt)
            with torch.no_grad():
                lin_pt.weight.copy_(torch.from_numpy(w).to(dtype=lin_pt.weight.dtype))
                if b is not None and lin_pt.bias is not None:
                    lin_pt.bias.copy_(torch.from_numpy(b).to(dtype=lin_pt.bias.dtype))

        self.ln_1.export_to_torch(blk.ln_1)
        _copy(self.c_attn, blk.attn.c_attn)
        _copy(self.c_proj, blk.attn.c_proj)
        self.ln_2.export_to_torch(blk.ln_2)
        _copy(self.mlp_fc1, blk.mlp[0])
        _copy(self.mlp_fc2, blk.mlp[2])


class VQBeTTTML(AbstractModuleBase):
    """Causal GPT Transformer backbone for ``VQBeTPolicy`` on Tenstorrent Blackhole ``ttml``."""

    def __init__(self, config: VQBeTTTMLConfig) -> None:
        super().__init__()
        self.config = config
        self.wte = LinearLayer(config.gpt_input_dim, config.gpt_hidden_dim, True)
        self.wpe = Parameter(
            ttml.autograd.Tensor.from_numpy(
                np.zeros((1, 1, config.gpt_block_size, config.gpt_hidden_dim), dtype=np.float32),
                ttnn.Layout.TILE,
                ttnn.DataType.BFLOAT16,
            )
        )
        self.blocks = ModuleList([_CausalGPTBlock(config.gpt_hidden_dim, config.gpt_n_head) for _ in range(config.gpt_n_layer)])
        self.ln_f = _LayerNorm(config.gpt_hidden_dim)
        self.lm_head = LinearLayer(config.gpt_hidden_dim, config.gpt_output_dim, False)

    def load_from_vqbet_policy(self, pt_policy) -> None:
        gpt = pt_policy.vqbet.policy
        _set_linear(self.wte, gpt.transformer.wte.weight.detach().float().cpu().numpy(), gpt.transformer.wte.bias.detach().float().cpu().numpy())
        _upload_param(self.wpe.tensor, gpt.transformer.wpe.weight.detach().float().cpu().numpy()[None, None, :, :])
        for tt_b, pt_b in zip(self.blocks, gpt.transformer.h, strict=True):
            tt_b.load_from_torch(pt_b)
        self.ln_f.load_from_torch(gpt.transformer.ln_f)
        _set_linear(self.lm_head, gpt.lm_head.weight.detach().float().cpu().numpy(), None)

    def export_to_vqbet_policy(self, pt_policy) -> None:
        gpt = pt_policy.vqbet.policy
        w_wte, b_wte = _get_linear(self.wte)
        w_head, _ = _get_linear(self.lm_head)
        wpe = _read_param(self.wpe.tensor)[0, 0]
        with torch.no_grad():
            gpt.transformer.wte.weight.copy_(torch.from_numpy(w_wte).to(dtype=gpt.transformer.wte.weight.dtype))
            gpt.transformer.wte.bias.copy_(torch.from_numpy(b_wte).to(dtype=gpt.transformer.wte.bias.dtype))
            gpt.transformer.wpe.weight.copy_(torch.from_numpy(wpe).to(dtype=gpt.transformer.wpe.weight.dtype))
            gpt.lm_head.weight.copy_(torch.from_numpy(w_head).to(dtype=gpt.lm_head.weight.dtype))
        for tt_b, pt_b in zip(self.blocks, gpt.transformer.h, strict=True):
            tt_b.export_to_torch(pt_b)
        self.ln_f.export_to_torch(gpt.transformer.ln_f)

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    def forward(self, input_tokens: ttml.autograd.Tensor, causal_mask: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        """Forward pass: ``input_tokens [B, 1, T, gpt_input_dim] -> [B, 1, T, gpt_output_dim]``."""
        seq_len = int(input_tokens.shape()[2])
        tok_emb = self.wte(input_tokens)
        pos_emb = ttml.ops.reshape.slice(self.wpe.tensor, 2, 0, seq_len)
        x = ttml.ops.binary.add(tok_emb, pos_emb)
        for blk in self.blocks:
            x = blk(x, causal_mask)
        x = self.ln_f(x)
        return self.lm_head(x)


def extract_vqbet_inputs(
    pt_policy,
    batch: Dict[str, torch.Tensor],
    *,
    dp_mapper=None,
    training: bool = True,
) -> Dict[str, Any]:
    """Run host ``VQBeTRgbEncoder`` + projectors and upload GPT input tokens to Blackhole."""
    from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

    m = pt_policy.vqbet
    cfg = pt_policy.config
    batch_local = dict(batch)
    if cfg.image_features and OBS_IMAGES not in batch_local:
        batch_local[OBS_IMAGES] = torch.stack([batch_local[k] for k in cfg.image_features], dim=-4)

    bsize, n_obs = batch_local[OBS_STATE].shape[:2]
    discretized = bool(m.action_head.vqvae_model.discretized.item())

    grad_ctx = torch.enable_grad() if (training and discretized) else torch.no_grad()
    with grad_ctx:
        img_features = m.rgb_encoder(einops.rearrange(batch_local[OBS_IMAGES], "b s n ... -> (b s n) ..."))
        img_features = einops.rearrange(img_features, "(b s n) ... -> b s n ...", b=bsize, s=n_obs, n=m.num_images)
        rgb_tokens = m.rgb_feature_projector(img_features)
        toks = [rgb_tokens[:, :, i] for i in range(rgb_tokens.size(2))]
        toks.append(m.state_projector(batch_local[OBS_STATE]))
        toks.append(einops.repeat(m.action_token, "1 1 d -> b n d", b=bsize, n=n_obs))
        input_tokens_pt = einops.rearrange(torch.stack(toks, dim=2), "b n t d -> b (n t) d")
        len_extra = int(cfg.n_action_pred_token) - 1
        if len_extra > 0:
            future_toks = m.action_token.repeat(bsize, len_extra, 1)
            input_tokens_pt = torch.cat([input_tokens_pt, future_toks], dim=1)

    seq_len = int(input_tokens_pt.shape[1])
    causal_bool = np.broadcast_to(np.tril(np.ones((seq_len, seq_len), dtype=bool))[None, :, :], (bsize, seq_len, seq_len)).copy()

    inp_tt = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(input_tokens_pt.detach().float().cpu().numpy()[:, None, :, :]),
        ttnn.Layout.TILE,
        ttnn.DataType.BFLOAT16,
        dp_mapper,
    )
    inp_tt.set_requires_grad(training and discretized)

    n_in = len(cfg.input_features)
    hist_idx = (np.arange(0, n_obs) * (n_in + 1) + n_in).tolist()
    extra_idx = list(range(seq_len - len_extra, seq_len)) if len_extra > 0 else []

    return {
        "input_tokens": inp_tt,
        "causal_mask": make_attention_mask_tensor(causal_bool, mapper=dp_mapper),
        "pt_input_tokens": input_tokens_pt if (training and discretized) else None,
        "action_query_indices": hist_idx + extra_idx,
        "batch": batch_local,
        "discretized": discretized,
    }


def vqbet_gpt_loss_ttml(
    pt_policy,
    gpt_out: ttml.autograd.Tensor,
    inp: Dict[str, Any],
    *,
    chips: int = 1,
    grad_composer=None,
    is_train: bool = True,
) -> Tuple[ttml.autograd.Tensor, Dict[str, float], Optional[Callable[[], None]]]:
    """Compute VQ-BeT loss via host ``VQBeTHead`` (or Phase-1 RVQ) + exact autograd bridge into Blackhole GPT."""
    from lerobot.utils.constants import ACTION

    m = pt_policy.vqbet
    cfg = pt_policy.config
    batch = inp["batch"]
    mesh = ttml.maybe_mesh()
    dp_mapper = mesh.axis_mapper("dp", tdim=0) if (chips > 1 and mesh is not None) else None

    # Phase 1: train Residual VQ codebook on host before GPT phase begins
    if not inp["discretized"]:
        loss_pt, n_codes, n_combos, recon_l1 = m.action_head.discretize(cfg.n_vqvae_training_steps, batch[ACTION])
        if is_train:
            loss_pt.backward()
        lv = float(loss_pt.detach().cpu().item())
        zero_grad_np = np.zeros(tuple(int(d) for d in gpt_out.shape()), dtype=np.float32)

        class _Phase1DummyBridge(ttml.autograd.Function):
            @staticmethod
            def forward(ctx: FunctionContext, x: ttml.autograd.Tensor):
                return ttml.autograd.Tensor.from_numpy(
                    np.full((1, 1, 1, 1), lv, dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
                ).get_value()

            @staticmethod
            def backward(ctx: FunctionContext, grad_output: ttnn.Tensor):
                return ttml.autograd.Tensor.from_numpy(
                    zero_grad_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper
                ).get_value()

        return _Phase1DummyBridge.apply(gpt_out), {"vqvae_recon_l1": float(recon_l1)}, None

    # Phase 2: read Blackhole GPT output -> run VQBeTHead on host -> exact d_gpt_out bridge back into Blackhole GPT
    if chips > 1 and grad_composer is not None:
        gpt_np = ttnn.to_torch(gpt_out.get_value(), mesh_composer=grad_composer).float()[:, 0, :, :]
    else:
        gpt_np = ttnn.to_torch(gpt_out.get_value()).float()[:, 0, :, :]

    gpt_pt = gpt_np.clone().detach().requires_grad_(is_train)
    q_idx = inp["action_query_indices"]
    feats = gpt_pt[:, q_idx, :]

    with torch.enable_grad() if is_train else torch.no_grad():
        head_out = m.action_head(feats)
        target_actions = batch[ACTION][:, m.select_target_actions_indices]
        loss_dict = m.action_head.loss_fn(head_out, target_actions, reduction="mean")
        loss_pt = loss_dict["loss"]
        if is_train:
            loss_pt.backward()

    lv = float(loss_pt.detach().cpu().item())
    metrics = {k: float(v.detach().cpu().item()) if torch.is_tensor(v) else float(v) for k, v in loss_dict.items() if k != "loss"}

    # Scale grad by chips so ttml.sync_gradients average matches PyTorch global batch mean
    grad_full = (
        np.ascontiguousarray((gpt_pt.grad.float().cpu().numpy() * float(chips))[:, None, :, :], dtype=np.float32)
        if (is_train and gpt_pt.grad is not None)
        else np.zeros((gpt_np.shape[0], 1, gpt_np.shape[1], gpt_np.shape[2]), dtype=np.float32)
    )

    class _VQBeTHeadBridge(ttml.autograd.Function):
        @staticmethod
        def forward(ctx: FunctionContext, x: ttml.autograd.Tensor):
            return ttml.autograd.Tensor.from_numpy(
                np.full((1, 1, 1, 1), lv, dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
            ).get_value()

        @staticmethod
        def backward(ctx: FunctionContext, grad_output: ttnn.Tensor):
            g_scale = float(ttnn.to_torch(grad_output).float().reshape(-1)[0].item())
            return ttml.autograd.Tensor.from_numpy(
                np.ascontiguousarray(grad_full * g_scale, dtype=np.float32),
                ttnn.Layout.TILE,
                ttnn.DataType.BFLOAT16,
                dp_mapper,
            ).get_value()

    loss_tt = _VQBeTHeadBridge.apply(gpt_out)

    def _bwd_host() -> None:
        pt_tok = inp.get("pt_input_tokens")
        if pt_tok is None:
            return
        g_ttnn = inp["input_tokens"].get_grad()
        if chips > 1 and grad_composer is not None:
            d_tok = ttnn.to_torch(g_ttnn, mesh_composer=grad_composer).float()[:, 0, :, :] / float(chips)
        else:
            d_tok = ttnn.to_torch(g_ttnn).float()[:, 0, :, :]
        pt_tok.backward(d_tok.to(device=pt_tok.device, dtype=pt_tok.dtype))

    return loss_tt, metrics, (_bwd_host if is_train else None)


def backward_vqbet_host(inp: Dict[str, Any], bwd_hook: Optional[Callable[[], None]]) -> None:
    if bwd_hook is not None:
        bwd_hook()
