"""Native Blackhole ``ttml`` trainer & module for LeRobot's ``PI0FastPolicy`` (Wave 1).

Ports the 18-layer PaliGemma-2B autoregressive FAST action-token backbone + ``lm_head``
from ``lerobot.policies.pi0_fast.modeling_pi0_fast.PI0FastPytorch`` onto Blackhole ``ttml``:
  - **1:1 weight loading & lossless export** back to unmodified ``PI0FastPolicy`` checkpoints
    (directly reloadable into ``PI0FastMegakernel``!)
  - **Full LoRA (`ttml.modules.LoraModel`) & 4-chip FSDP (`ttml.fsdp.fully_shard`) support**
  - **Exact next-token masked cross-entropy loss & gradient parity** vs PyTorch CPU
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import ttml
import ttnn
from ttml.modules import AbstractModuleBase, LinearLayer, LoraConfig, LoraModel, ModuleList

from tt_lerobot.models.joint_vla_ttml import masked_cross_entropy_loss
from tt_lerobot.models.model_utils import get_linear_merged, mesh_data_size, read_param_any_topology
from tt_lerobot.models.pi05_ttml import _PaliGemmaLayer, _set_gemma_norm, _set_linear
from tt_lerobot.ops.attention import make_attention_mask_tensor, vla_sdpa
from tt_lerobot.ops.norms import GemmaRMSNorm
from tt_lerobot.ops.rope import apply_hf_rope, build_hf_rope_cos_sin


@dataclass(frozen=True)
class PI0FastTTMLConfig:
    vlm_width: int = 2048
    vlm_mlp_dim: int = 16384
    depth: int = 18
    num_heads: int = 8
    num_kv_heads: int = 1
    head_dim: int = 256
    vocab_size: int = 257152
    rms_norm_eps: float = 1e-6
    rope_max_wavelength: float = 10_000.0
    runner_type: str = "default"

    @classmethod
    def from_pi0_fast_policy(cls, pt_policy, *, runner_type: str = "default") -> "PI0FastTTMLConfig":
        lm = pt_policy.model.paligemma_with_expert.paligemma.model.language_model
        lcfg = lm.config
        lm_head = pt_policy.model.paligemma_with_expert.paligemma.lm_head
        return cls(
            vlm_width=int(lcfg.hidden_size),
            vlm_mlp_dim=int(lcfg.intermediate_size),
            depth=len(lm.layers),
            num_heads=int(lcfg.num_attention_heads),
            num_kv_heads=int(lcfg.num_key_value_heads),
            head_dim=int(getattr(lcfg, "head_dim", lcfg.hidden_size // lcfg.num_attention_heads)),
            vocab_size=int(lm_head.weight.shape[0]),
            rms_norm_eps=float(getattr(lcfg, "rms_norm_eps", 1e-6)),
            rope_max_wavelength=float(getattr(lcfg, "rope_theta", 10_000.0)),
            runner_type=runner_type,
        )


class PI0FastTTML(AbstractModuleBase):
    """Native Blackhole ``ttml`` mirror of ``PI0FastPytorch`` PaliGemma-2B AR decoder + ``lm_head``."""

    def __init__(self, config: PI0FastTTMLConfig) -> None:
        super().__init__()
        self.config = config
        q_out = config.num_heads * config.head_dim
        kv_out = config.num_kv_heads * config.head_dim
        self.vlm_layers = ModuleList(
            [_PaliGemmaLayer(config.vlm_width, config.vlm_mlp_dim, q_out, kv_out, config.rms_norm_eps) for _ in range(config.depth)]
        )
        self.vlm_norm = GemmaRMSNorm(config.vlm_width, eps=config.rms_norm_eps)
        self.lm_head = LinearLayer(config.vlm_width, config.vocab_size, has_bias=False)
        self._fsdp_modules: List[AbstractModuleBase] = []

    def trainable_parameters(self) -> Dict[str, ttml.autograd.Tensor]:
        return {k: v for k, v in self.parameters().items() if v.get_requires_grad()}

    def inject_vlm_lora(
        self,
        rank: int = 8,
        alpha: float = 16.0,
        target_modules: Optional[List[str]] = None,
        lora_dropout: float = 0.0,
    ) -> LoraModel:
        targets = target_modules or [r"vlm_layers\.\d+\.self_attn\.(q_proj|v_proj)$"]
        lora_cfg = LoraConfig(
            rank=rank,
            alpha=alpha,
            target_modules=targets,
            trainable_modules=["vlm_norm", "lm_head"],
            lora_dropout=lora_dropout,
        )
        return LoraModel(self, lora_cfg)

    def apply_fsdp(
        self,
        *,
        mesh_axis: str = "fsdp",
        reshard_after_forward: bool = True,
        replicate: Tuple[str, ...] = (r"bias$", r"layernorm\.weight$", r"norm\.weight$"),
    ) -> int:
        mesh = ttml.mesh()
        fsdp_size = int(mesh.axis_size(mesh_axis))
        min_out = 32 * fsdp_size
        sharded: List[AbstractModuleBase] = []
        for layer in self.vlm_layers:
            for sub in (
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
                layer.self_attn.o_proj,
                layer.mlp,
            ):
                if isinstance(sub, LinearLayer):
                    if sub.out_features % min_out != 0 or sub.in_features % 32 != 0:
                        continue
                ttml.fsdp.fully_shard(sub, mesh_axis=mesh_axis, reshard_after_forward=reshard_after_forward, replicate=replicate)
                sharded.append(sub)
        if self.config.vocab_size >= min_out and self.config.vocab_size % min_out == 0 and self.config.vlm_width % 32 == 0:
            ttml.fsdp.fully_shard(self.lm_head, mesh_axis=mesh_axis, reshard_after_forward=reshard_after_forward, replicate=replicate)
            sharded.append(self.lm_head)
        self._fsdp_modules = sharded
        return len(sharded)

    def load_from_pi0_fast_policy(self, pt_policy) -> None:
        pg = pt_policy.model.paligemma_with_expert.paligemma
        lm = pg.model.language_model
        for dst, src in zip(self.vlm_layers, lm.layers, strict=True):
            _set_gemma_norm(dst.input_layernorm, src.input_layernorm.weight.detach().float().cpu().numpy())
            _set_gemma_norm(dst.post_attention_layernorm, src.post_attention_layernorm.weight.detach().float().cpu().numpy())
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                _set_linear(getattr(dst.self_attn, proj), getattr(src.self_attn, proj).weight.detach().float().cpu().numpy())
            for proj in ("gate_proj", "up_proj", "down_proj"):
                _set_linear(getattr(dst.mlp, proj), getattr(src.mlp, proj).weight.detach().float().cpu().numpy())
        _set_gemma_norm(self.vlm_norm, lm.norm.weight.detach().float().cpu().numpy())
        _set_linear(self.lm_head, pg.lm_head.weight.detach().float().cpu().numpy())

    def export_to_pi0_fast_policy(self, pt_policy) -> None:
        pg = pt_policy.model.paligemma_with_expert.paligemma
        lm = pg.model.language_model
        with torch.no_grad():
            for src, dst in zip(self.vlm_layers, lm.layers, strict=True):
                dst.input_layernorm.weight.copy_(
                    torch.from_numpy(read_param_any_topology(src.input_layernorm.weight.tensor).reshape(-1)).to(
                        dtype=dst.input_layernorm.weight.dtype
                    )
                )
                dst.post_attention_layernorm.weight.copy_(
                    torch.from_numpy(read_param_any_topology(src.post_attention_layernorm.weight.tensor).reshape(-1)).to(
                        dtype=dst.post_attention_layernorm.weight.dtype
                    )
                )
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    w, _ = get_linear_merged(getattr(src.self_attn, proj))
                    dp = getattr(dst.self_attn, proj)
                    dp.weight.copy_(torch.from_numpy(w).to(dtype=dp.weight.dtype))
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    w, _ = get_linear_merged(getattr(src.mlp, proj))
                    dp = getattr(dst.mlp, proj)
                    dp.weight.copy_(torch.from_numpy(w).to(dtype=dp.weight.dtype))
            lm.norm.weight.copy_(
                torch.from_numpy(read_param_any_topology(self.vlm_norm.weight.tensor).reshape(-1)).to(dtype=lm.norm.weight.dtype)
            )
            w_lm, _ = get_linear_merged(self.lm_head)
            pg.lm_head.weight.copy_(torch.from_numpy(w_lm).to(dtype=pg.lm_head.weight.dtype))

    def forward(
        self,
        prefix_embs: ttml.autograd.Tensor,
        attn_mask: ttml.autograd.Tensor,
        cos: ttml.autograd.Tensor,
        sin: ttml.autograd.Tensor,
        *,
        logit_start: int = 0,
        logit_end: Optional[int] = None,
    ) -> ttml.autograd.Tensor:
        """Run PaliGemma-2B AR decoder and return logits ``[B, 1, span, vocab_size]``."""
        cfg = self.config
        h = prefix_embs
        mem_eff = cfg.runner_type == "memory_efficient"
        for layer in self.vlm_layers:
            normed = layer.input_layernorm(h)
            q = apply_hf_rope(ttml.ops.multi_head_utils.split_heads(layer.self_attn.q_proj(normed), cfg.num_heads), cos, sin)
            k = apply_hf_rope(ttml.ops.multi_head_utils.split_heads(layer.self_attn.k_proj(normed), cfg.num_kv_heads), cos, sin)
            v = ttml.ops.multi_head_utils.split_heads(layer.self_attn.v_proj(normed), cfg.num_kv_heads)
            attn = ttml.ops.multi_head_utils.heads_fusion(vla_sdpa(q, k, v, attn_mask))
            res1 = ttml.ops.binary.add(h, layer.self_attn.o_proj(attn))
            if mem_eff:
                mlp_out = ttml.models.memory_efficient_runner(
                    lambda x, _m, _l=layer: _l.mlp(_l.post_attention_layernorm(x)), res1, None
                )
            else:
                mlp_out = layer.mlp(layer.post_attention_layernorm(res1))
            h = ttml.ops.binary.add(res1, mlp_out)

        seq_len = int(h.shape()[2])
        end = seq_len if logit_end is None else int(logit_end)
        if logit_start > 0 or end < seq_len:
            h = ttml.ops.reshape.slice(h, 2, int(logit_start), end)
        return self.lm_head(self.vlm_norm(h))


def extract_pi0_fast_inputs(
    pt_policy,
    batch: Dict[str, torch.Tensor],
    *,
    dp_mapper=None,
) -> Dict[str, Any]:
    """Prepare Blackhole tensors for one π0-FAST autoregressive next-token CE training step."""
    from lerobot.policies.common.vla_utils import make_att_2d_masks
    from lerobot.utils.constants import (
        ACTION_TOKENS,
        ACTION_TOKEN_MASK,
        OBS_LANGUAGE_ATTENTION_MASK,
        OBS_LANGUAGE_TOKENS,
    )

    m = pt_policy.model
    with torch.no_grad():
        images, img_masks = pt_policy._preprocess_images(batch)
        tokens = batch[OBS_LANGUAGE_TOKENS]
        masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        fast_tokens = batch[ACTION_TOKENS]
        fast_masks = batch[ACTION_TOKEN_MASK]

        prefix_embs, prefix_pad, prefix_att, _, num_fast = m.embed_prefix_fast(
            images, img_masks, tokens, masks, fast_action_tokens=fast_tokens, fast_action_masks=fast_masks
        )
        bsize, seq_len, _ = prefix_embs.shape
        att_2d = make_att_2d_masks(prefix_pad, prefix_att).cpu().numpy()
        pos_ids = (torch.cumsum(prefix_pad, dim=1) - 1).clamp_min(0).cpu().numpy()

        # Predict the FAST action token span (shifted by 1 for causal next-token CE)
        fast_start = seq_len - int(num_fast)
        logit_start = max(0, fast_start - 1)
        logit_end = seq_len - 1
        span = logit_end - logit_start
        ft_np = fast_tokens.long().cpu().numpy()[:, :span]
        fm_np = fast_masks.bool().cpu().numpy()[:, :span]
        targets_u32 = np.where(fm_np, ft_np, 0).astype(np.uint32)
        t_mask = np.zeros((bsize, 1, span, 1), dtype=np.float32)
        t_mask[:, 0, :, 0] = fm_np.astype(np.float32)

    head_dim = int(m.paligemma_with_expert.paligemma.model.language_model.config.head_dim)
    cos, sin = build_hf_rope_cos_sin(pos_ids, head_dim, 10_000.0, mapper=dp_mapper)
    dp_size = mesh_data_size(dp_mapper)
    valid_per_shard = max(1.0, float(t_mask.sum()) / float(dp_size))

    emb_tt = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(prefix_embs.float().cpu().numpy()[:, None, :, :]),
        ttnn.Layout.TILE,
        ttnn.DataType.BFLOAT16,
        dp_mapper,
    )
    emb_tt.set_requires_grad(False)
    tgt_tt = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(targets_u32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, dp_mapper
    )
    mask_tt = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(t_mask), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper
    )
    mask_tt.set_requires_grad(False)
    return {
        "prefix_embs": emb_tt,
        "attn_mask": make_attention_mask_tensor(att_2d, mapper=dp_mapper),
        "cos": cos,
        "sin": sin,
        "logit_start": logit_start,
        "logit_end": logit_end,
        "targets_u32": tgt_tt,
        "text_loss_mask": mask_tt,
        "valid_token_count": valid_per_shard,
    }
