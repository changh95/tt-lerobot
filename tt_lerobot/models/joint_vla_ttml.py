"""Joint System 2 + System 1 Text+Action VLA Training on Blackhole TTML (Track 3B / FineART-VLA).

Extends ``PI05FlowMatchingTTML`` with a tied/trainable language modeling head
(``vlm_norm: GemmaRMSNorm`` + ``lm_head: LinearLayer(vlm_width, vocab_size)``) so a **single
fused prefix/suffix pass** on Blackhole simultaneously trains:
  1. **System 2 language reasoning** (``masked_cross_entropy_loss`` over autoregressive
     subtask/QA/reasoning target tokens produced by ``lerobot-annotate`` or VLM supervision),
     using native ``ttml.ops.loss.cross_entropy_loss(..., ReduceType.NONE)`` + exact valid-token
     normalization.
  2. **System 1 continuous action generation** (``masked_mse_loss`` flow-matching velocity
     objective on the Gemma-300M AdaRMS Action Expert).

Supports optional **Knowledge Insulation** (``knowledge_insulation=True``): detaches
``(K_vlm, V_vlm)`` entering the Action Expert so System 1 flow gradients do not distort
System 2 language representations while System 2 cross-entropy gradients still train the VLM
(exact ``FineARTVLAPolicy`` / ``π0.5`` co-training semantics).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import ttml
import ttnn
from ttml.modules import LinearLayer

from tt_lerobot.models.pi05_ttml import (
    PI05FlowMatchingTTML,
    PI05TTMLConfig,
    _get_gemma_norm,
    _get_linear,
    _set_gemma_norm,
    _set_linear,
)
from tt_lerobot.ops.attention import vla_sdpa
from tt_lerobot.ops.losses import masked_mse_loss
from tt_lerobot.ops.norms import GemmaRMSNorm
from tt_lerobot.ops.rope import apply_hf_rope


def masked_cross_entropy_loss(
    logits: ttml.autograd.Tensor,
    targets_u32: ttml.autograd.Tensor,
    text_loss_mask: ttml.autograd.Tensor,
    *,
    valid_token_count: float,
) -> ttml.autograd.Tensor:
    """Exact masked causal cross-entropy loss on Blackhole ``ttml``.

    Args:
        logits: ``[B, 1, T, V]`` BF16 logits from ``lm_head(vlm_norm(vlm_h))``.
        targets_u32: ``[B, T]`` UINT32 ROW_MAJOR target token IDs (masked positions set to 0).
        text_loss_mask: ``[B, 1, T, 1]`` BF16 float mask (1.0 on supervised text tokens, 0.0 elsewhere).
        valid_token_count: Total supervised tokens per DP shard (scalar float >= 1.0).
    """
    per_tok = ttml.ops.loss.cross_entropy_loss(logits, targets_u32, ttml.ops.ReduceType.NONE)  # [B, 1, T, 1]
    masked = ttml.ops.binary.mul(per_tok, text_loss_mask)
    sh = list(masked.shape())
    numel = float(int(np.prod(sh)))
    mean_val = ttml.ops.unary.mean(masked)
    return ttml.ops.binary.mul(mean_val, numel / max(float(valid_token_count), 1.0))


@dataclass(frozen=True)
class JointVLATTMLConfig:
    """Config combining ``PI05TTMLConfig`` with System 2 language head parameters."""

    pi05: PI05TTMLConfig
    vocab_size: int = 257152  # PaliGemma vocab size (or smaller in unit tests)
    flow_loss_weight: float = 1.0
    text_loss_weight: float = 1.0


class JointTextActionVLATTML(PI05FlowMatchingTTML):
    """Unified System 2 (Text CE) + System 1 (Flow-Matching Action) VLA on Blackhole TTML."""

    def __init__(self, joint_config: JointVLATTMLConfig) -> None:
        self.joint_config = joint_config
        super().__init__(joint_config.pi05)
        self.vlm_norm = GemmaRMSNorm(joint_config.pi05.vlm_width, eps=joint_config.pi05.rms_norm_eps)
        self.lm_head = LinearLayer(joint_config.pi05.vlm_width, joint_config.vocab_size, has_bias=False)
        # Re-apply freeze policy while keeping vlm_norm and lm_head trainable for System 2 loss
        self._apply_freeze_policy()
        self.vlm_norm.weight.tensor.set_requires_grad(True)
        self.lm_head.weight.tensor.set_requires_grad(True)
        self._vlm_has_trainable = True

    def apply_fsdp(
        self,
        *,
        mesh_axis: str = "fsdp",
        reshard_after_forward: bool = True,
        replicate: Tuple[str, ...] = (r"bias$", r"layernorm\.weight$", r"norm\.weight$"),
    ) -> int:
        count = super().apply_fsdp(
            mesh_axis=mesh_axis,
            reshard_after_forward=reshard_after_forward,
            replicate=replicate,
        )
        mesh = ttml.mesh()
        fsdp_size = int(mesh.axis_size(mesh_axis))
        min_out = 32 * fsdp_size
        if (
            self.joint_config.vocab_size >= min_out
            and self.joint_config.vocab_size % min_out == 0
            and self.config.vlm_width % 32 == 0
        ):
            ttml.fsdp.fully_shard(
                self.lm_head,
                mesh_axis=mesh_axis,
                reshard_after_forward=reshard_after_forward,
                replicate=replicate,
            )
            self._fsdp_modules.append(self.lm_head)
            count += 1
        return count

    def load_vlm_head_from_arrays(self, norm_weight_1d: np.ndarray, lm_head_weight_2d: np.ndarray) -> None:
        """Load ``vlm_norm`` ``[H]`` and ``lm_head`` ``[V, H]`` weights onto Blackhole."""
        _set_gemma_norm(self.vlm_norm, norm_weight_1d)
        _set_linear(self.lm_head, lm_head_weight_2d)

    def load_from_fineart_or_pi05_policy(self, pt_policy) -> None:
        """Load PaliGemma-2B + Gemma-300M + ``vlm_norm`` + ``lm_head`` from upstream ``PI05Policy`` / ``FineARTVLAPolicy``."""
        self.load_from_pi05_policy(pt_policy)
        lm = pt_policy.model.paligemma_with_expert.paligemma.model.language_model
        _set_gemma_norm(self.vlm_norm, lm.norm.weight.detach().float().cpu().numpy())
        lm_head = pt_policy.model.paligemma_with_expert.paligemma.lm_head
        _set_linear(self.lm_head, lm_head.weight.detach().float().cpu().numpy())

    def inject_vlm_lora(
        self,
        rank: int = 8,
        alpha: float = 16.0,
        target_modules: Optional[List[str]] = None,
        lora_dropout: float = 0.0,
    ):
        """Inject LoRA into PaliGemma-2B layers while keeping Expert + System 2 vlm_norm/lm_head trainable."""
        from ttml.modules import LoraConfig, LoraModel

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
            "vlm_norm",
            "lm_head",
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

    def export_vlm_head_to_policy(self, pt_policy) -> None:
        """Export ``vlm_norm`` + ``lm_head`` + full π0.5 weights back to upstream policy (FSDP/LoRA safe)."""
        from tt_lerobot.models.model_utils import get_linear_merged, read_param_any_topology

        self.export_to_pi05_policy(pt_policy)
        with torch.no_grad():
            lm = pt_policy.model.paligemma_with_expert.paligemma.model.language_model
            vn = read_param_any_topology(self.vlm_norm.weight.tensor).reshape(-1)
            lm.norm.weight.copy_(torch.from_numpy(vn).to(dtype=lm.norm.weight.dtype))
            lm_head = pt_policy.model.paligemma_with_expert.paligemma.lm_head
            w, _ = get_linear_merged(self.lm_head)
            lm_head.weight.copy_(torch.from_numpy(w).to(dtype=lm_head.weight.dtype))

    def forward_joint(
        self,
        noisy_actions: ttml.autograd.Tensor,
        time_emb_sin: ttml.autograd.Tensor,
        mask_action: ttml.autograd.Tensor,
        cos_exp: ttml.autograd.Tensor,
        sin_exp: ttml.autograd.Tensor,
        *,
        prefix_embs: ttml.autograd.Tensor,
        mask_prefix: ttml.autograd.Tensor,
        cos_prefix: ttml.autograd.Tensor,
        sin_prefix: ttml.autograd.Tensor,
        text_slice_start: int = 0,
        text_slice_end: Optional[int] = None,
    ) -> Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]:
        """Single fused pass returning ``(action_velocity_pred, text_logits)``.

        Unlike action-only ``PI05FlowMatchingTTML.forward`` (which skips the final VLM layer's
        o_proj + MLP), ``forward_joint`` completes all ``depth`` VLM layers and projects the
        supervised text token span through ``lm_head(vlm_norm(vlm_h))``.
        """
        cfg = self.config
        H_q = cfg.num_heads
        H_kv = cfg.num_kv_heads
        mem_eff = cfg.runner_type == "memory_efficient"

        exp_h = self.action_in_proj(noisy_actions)
        adarms_cond = ttml.ops.unary.silu(
            self.time_mlp_out(ttml.ops.unary.silu(self.time_mlp_in(time_emb_sin)))
        )

        assert self.vlm_layers is not None
        vlm_h = prefix_embs
        for i in range(cfg.depth):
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

            # Complete ALL depth VLM layers (including final layer i == depth - 1) for System 2 logits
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

            # Knowledge Insulation: detach K/V entering System 1 Expert while keeping System 2 VLM live
            if cfg.knowledge_insulation:
                k_for_action = ttml.autograd.create_tensor(k_vlm.get_value(), requires_grad=False)
                v_for_action = ttml.autograd.create_tensor(v_vlm.get_value(), requires_grad=False)
            else:
                k_for_action, v_for_action = k_vlm, v_vlm

            exp_h = self.expert_layers[i](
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

        # System 1 output: flow-matching velocity
        suffix_out, _ = self.expert_norm(exp_h, adarms_cond)
        v_pred = self.action_out_proj(suffix_out)

        # System 2 output: autoregressive text logits over [text_slice_start : text_slice_end]
        seq_p = int(vlm_h.shape()[2])
        end = seq_p if text_slice_end is None else int(text_slice_end)
        if text_slice_start > 0 or end < seq_p:
            text_h = ttml.ops.reshape.slice(vlm_h, 2, int(text_slice_start), end)
        else:
            text_h = vlm_h
        text_logits = self.lm_head(self.vlm_norm(text_h))
        return v_pred, text_logits

    def compute_joint_loss(
        self,
        v_pred: ttml.autograd.Tensor,
        target_velocity: ttml.autograd.Tensor,
        action_loss_mask: ttml.autograd.Tensor,
        action_valid_count: float,
        text_logits: ttml.autograd.Tensor,
        text_targets_u32: ttml.autograd.Tensor,
        text_loss_mask: ttml.autograd.Tensor,
        text_valid_count: float,
    ) -> Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor, ttml.autograd.Tensor]:
        """Return ``(total_loss, flow_loss, text_loss)``."""
        flow_loss = masked_mse_loss(v_pred, target_velocity, action_loss_mask, valid_count=action_valid_count)
        text_loss = masked_cross_entropy_loss(
            text_logits, text_targets_u32, text_loss_mask, valid_token_count=text_valid_count
        )
        fw = float(self.joint_config.flow_loss_weight)
        tw = float(self.joint_config.text_loss_weight)
        total = ttml.ops.binary.add(
            ttml.ops.binary.mul(flow_loss, fw),
            ttml.ops.binary.mul(text_loss, tw),
        )
        return total, flow_loss, text_loss


def extract_fineart_text_targets(
    batch: Dict[str, torch.Tensor],
    prefix_seq_len: int,
    *,
    dp_mapper: Any = None,
    dp_size: int = 1,
) -> Optional[Tuple[int, int, ttml.autograd.Tensor, ttml.autograd.Tensor, float]]:
    """Build shifted next-token CE targets for FineART-VLA System 2 language supervision.

    Honors ``observation.language.causal_marks`` (target assistant span) when present, otherwise
    supervises all valid language token transitions in ``observation.language.tokens``.
    Returns ``None`` if the batch has fewer than 2 language tokens or zero valid targets.
    """
    from lerobot.utils.constants import (
        OBS_LANGUAGE_ATTENTION_MASK,
        OBS_LANGUAGE_CAUSAL_MARKS,
        OBS_LANGUAGE_TOKENS,
    )

    if OBS_LANGUAGE_TOKENS not in batch or OBS_LANGUAGE_ATTENTION_MASK not in batch:
        return None
    lang_tokens = batch[OBS_LANGUAGE_TOKENS].long().cpu().numpy()  # [B, L]
    lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK].bool().cpu().numpy()  # [B, L]
    B, L = lang_tokens.shape
    if L < 2:
        return None
    valid = lang_masks[:, :-1] & lang_masks[:, 1:]
    causal_marks = batch.get(OBS_LANGUAGE_CAUSAL_MARKS)
    if causal_marks is not None:
        cm = torch.as_tensor(causal_marks, dtype=torch.bool).cpu().numpy()
        if cm.shape == (B, L) and bool(cm[:, 1:].any()):
            valid = valid & cm[:, 1:]
    if not bool(valid.any()):
        return None

    text_start = prefix_seq_len - L
    span = L - 1
    targets = np.where(valid, lang_tokens[:, 1:], 0).astype(np.uint32)
    mask = np.zeros((B, 1, span, 1), dtype=np.float32)
    mask[:, 0, :, 0] = valid.astype(np.float32)

    valid_per_shard = max(1.0, float(mask.sum()) / float(max(dp_size, 1)))
    targets_tt = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(targets), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, dp_mapper
    )
    mask_tt = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(mask), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper
    )
    return text_start, text_start + span, targets_tt, mask_tt, valid_per_shard
