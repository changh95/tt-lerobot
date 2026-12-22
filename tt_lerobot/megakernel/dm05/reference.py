"""Standalone folded-math PyTorch reference for DM0.5 (exact match to 3 Blackhole megakernel stages)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from . import config as C
from .weights import DM05FoldedWeights


def _rms_norm_unit(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


def _layer_norm_unit(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    mu = xf.mean(dim=-1, keepdim=True)
    var = (xf - mu).pow(2).mean(dim=-1, keepdim=True)
    return (xf - mu) * torch.rsqrt(var + eps)


def _apply_rope_signed(x: torch.Tensor, cos: torch.Tensor, sin_signed: torch.Tensor) -> torch.Tensor:
    """Apply split-half RoPE matching our Blackhole kernel:
      out[:d/2] = x[:d/2]*cos[:d/2] + x[d/2:]*sin_signed[:d/2]
      out[d/2:] = x[d/2:]*cos[d/2:] + x[:d/2]*sin_signed[d/2:]
    ``x``: ``[H, L, D]``, ``cos/sin_signed``: ``[L, D]``.
    """
    d2 = x.shape[-1] // 2
    x0, x1 = x[..., :d2], x[..., d2:]
    c0, c1 = cos[None, :, :d2], cos[None, :, d2:]
    s0, s1 = sin_signed[None, :, :d2], sin_signed[None, :, d2:]
    o0 = x0 * c0 + x1 * s0
    o1 = x1 * c1 + x0 * s1
    return torch.cat([o0, o1], dim=-1)


@torch.no_grad()
def ref_vision(w: DM05FoldedWeights, im2col: torch.Tensor) -> torch.Tensor:
    """Reference Stage 1 (``DM05_VISION``): ``im2col [num_cams*1024, 608]`` -> ``img_feats [num_cams*256, 2560]``."""
    num_cams = im2col.shape[0] // C.PATCHES_PER_CAM
    outs: List[torch.Tensor] = []
    for cam in range(num_cams):
        inp = im2col[cam * C.PATCHES_PER_CAM : (cam + 1) * C.PATCHES_PER_CAM].float()
        x = inp @ w.w_patch + w.pos_plus_b_patch  # [1024, 1152]
        for lay in w.siglip_layers:
            xn = _layer_norm_unit(x, C.S_LN_EPS)
            qkv = xn @ lay.w_qkv + lay.b_qkv  # [1024, 4608]
            q, k, v = qkv.split(C.S_DCTX * 32, dim=-1)
            q = q.reshape(C.PATCHES_PER_CAM, C.S_HEADS, C.S_HD_PAD).transpose(0, 1)  # [16, 1024, 96]
            k = k.reshape(C.PATCHES_PER_CAM, C.S_HEADS, C.S_HD_PAD).transpose(0, 1)
            v = v.reshape(C.PATCHES_PER_CAM, C.S_HEADS, C.S_HD_PAD).transpose(0, 1)
            att = torch.softmax(torch.matmul(q, k.transpose(-1, -2)), dim=-1)
            ctx = torch.matmul(att, v).transpose(0, 1).reshape(C.PATCHES_PER_CAM, C.S_DCTX * 32)
            x = x + ctx @ lay.w_o + lay.b_o
            xn2 = _layer_norm_unit(x, C.S_LN_EPS)
            h = F.gelu(xn2 @ lay.w_fc1 + lay.b_fc1, approximate="tanh")
            x = x + h @ lay.w_fc2 + lay.b_fc2
        # PostLN with weight & bias
        x_post = _layer_norm_unit(x, C.S_LN_EPS) * w.post_ln_w[None, :] + w.post_ln_b[None, :]
        # 2x2 AvgPool: [32, 32, 1152] -> [16, 16, 1152] -> [256, 1152]
        x_pool = (
            F.avg_pool2d(x_post.transpose(0, 1).reshape(1, C.S_HIDDEN, 32, 32), kernel_size=2, stride=2)
            .flatten(2)
            .transpose(1, 2)[0]
        )
        # mm_soft_emb_norm (RMSNorm) + mm_input_projection (folded)
        x_norm = _rms_norm_unit(x_pool, C.S_LN_EPS)
        outs.append(x_norm @ w.w_proj_folded)
    return torch.cat(outs, dim=0)  # [num_cams * 256, 2560]


@torch.no_grad()
def ref_prefix(
    w: DM05FoldedWeights,
    img_feats: torch.Tensor,
    inputs: Dict,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Reference Stage 2 (``DM05_PREFIX``): returns ``(k_caches[34], v_caches[34])`` each ``[4, P, 256]``."""
    tok_u32 = inputs["tokens"].view(torch.uint32).reshape(-1).to(torch.int64)
    p = tok_u32.numel()
    mask_2d = inputs["prefix_mask_2d"].float()  # [P, P]
    cos_sl = inputs["cos_p_sl"].float()
    sin_sl = inputs["sin_p_sl"].float()
    cos_fu = inputs["cos_p_fu"].float()
    sin_fu = inputs["sin_p_fu"].float()

    # Assemble interleaved embeddings
    x = torch.empty(p, C.V_HIDDEN, dtype=torch.float32)
    for i in range(p):
        tk = int(tok_u32[i].item())
        if tk & C.IMG_SENTINEL_BIT:
            x[i] = img_feats[tk & 0x7FFFFFFF].float()
        else:
            x[i] = w.embed_tokens[tk].float() * C.V_EMB_SCALE

    k_caches: List[torch.Tensor] = []
    v_caches: List[torch.Tensor] = []
    for l, lay in enumerate(w.vlm_layers):
        xn = _rms_norm_unit(x, C.V_RMS_EPS)
        qkv = xn @ lay.w_qkv  # [P, 4096]
        q = qkv[:, :2048].reshape(p, C.V_HQ, C.V_HD_RAW).transpose(0, 1)  # [8, P, 256]
        k = qkv[:, 2048:3072].reshape(p, C.V_HKV, C.V_HD_RAW).transpose(0, 1)  # [4, P, 256]
        v = qkv[:, 3072:4096].reshape(p, C.V_HKV, C.V_HD_RAW).transpose(0, 1)  # [4, P, 256]

        q = _rms_norm_unit(q, C.V_RMS_EPS) * lay.q_norm_w_scaled[None, None, :]
        k = _rms_norm_unit(k, C.V_RMS_EPS) * lay.k_norm_w[None, None, :]

        cos, sin = (cos_fu, sin_fu) if lay.is_full_attn else (cos_sl, sin_sl)
        q = _apply_rope_signed(q, cos, sin)
        k = _apply_rope_signed(k, cos, sin)

        k_caches.append(k.clone())
        v_caches.append(v.clone())
        if l == C.V_L - 1:
            break

        k_rep = k.repeat_interleave(C.V_GQA, dim=0)
        v_rep = v.repeat_interleave(C.V_GQA, dim=0)
        scores = torch.matmul(q, k_rep.transpose(-1, -2)) + mask_2d[None, :, :]
        probs = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v_rep).transpose(0, 1).reshape(p, 2048)

        o_out = ctx @ lay.w_o
        o_norm = _rms_norm_unit(o_out, C.V_RMS_EPS) * lay.post_attn_ln_w[None, :]
        x = x + o_norm

        xn2 = _rms_norm_unit(x, C.V_RMS_EPS)
        gu = xn2 @ lay.w_gu
        up, gate = gu[:, : C.V_INTER], gu[:, C.V_INTER :]
        h = F.gelu(gate, approximate="tanh") * up
        d_out = h @ lay.w_down
        d_norm = _rms_norm_unit(d_out, C.V_RMS_EPS) * lay.post_mlp_ln_w[None, :]
        x = x + d_norm

    return k_caches, v_caches


@torch.no_grad()
def ref_expert(
    w: DM05FoldedWeights,
    k_caches: List[torch.Tensor],
    v_caches: List[torch.Tensor],
    inputs: Dict,
    *,
    num_steps: int = 10,
    dt: float | None = None,
) -> torch.Tensor:
    """Reference Stage 3 (``DM05_EXPERT``): returns denoised ``x_0 [S, 32]`` fp32."""
    step_dt = (-1.0 / float(num_steps)) if dt is None else float(dt)
    mod_tab = w.precompute_step_mod_table(num_steps, step_dt)  # [N, 206, 1024]

    x_t = inputs["noise"].float().clone()  # [S, 32]
    s_len = x_t.shape[0]
    pmask = inputs["exp_pmask"][0].float()[None, :]  # [1, P]
    smask = inputs["exp_smask"].float()  # [S, S]
    full_mask = torch.cat([pmask.expand(s_len, -1), smask], dim=-1)  # [S, P+S]
    cos_sl = inputs["cos_e_sl"].float()
    sin_sl = inputs["sin_e_sl"].float()
    cos_fu = inputs["cos_e_fu"].float()
    sin_fu = inputs["sin_e_fu"].float()

    for step in range(num_steps):
        x = x_t @ w.w_action_in_masked + w.b_action_in[None, :]  # [S, 1024]
        for l, lay in enumerate(w.expert_layers):
            base = 6 * l
            s1_in = mod_tab[step, base + 0][None, :]
            sh_in = mod_tab[step, base + 1][None, :]
            gw_att = mod_tab[step, base + 2][None, :]
            s1_mlp = mod_tab[step, base + 3][None, :]
            sh_mlp = mod_tab[step, base + 4][None, :]
            gw_mlp = mod_tab[step, base + 5][None, :]

            prenorm = _rms_norm_unit(x, C.E_RMS_EPS) * s1_in + sh_in
            qkv = prenorm @ lay.w_qkv
            q = qkv[:, :2048].reshape(s_len, C.E_HQ, C.E_HD_RAW).transpose(0, 1)
            k = qkv[:, 2048:3072].reshape(s_len, C.E_HKV, C.E_HD_RAW).transpose(0, 1)
            v = qkv[:, 3072:4096].reshape(s_len, C.E_HKV, C.E_HD_RAW).transpose(0, 1)

            q = _rms_norm_unit(q, C.E_RMS_EPS) * lay.q_norm_w_scaled[None, None, :]
            k = _rms_norm_unit(k, C.E_RMS_EPS) * lay.k_norm_w[None, None, :]

            cos, sin = (cos_fu, sin_fu) if lay.is_full_attn else (cos_sl, sin_sl)
            q = _apply_rope_signed(q, cos, sin)
            k = _apply_rope_signed(k, cos, sin)

            k_all = torch.cat([k_caches[l], k], dim=1)  # [4, P+S, 256]
            v_all = torch.cat([v_caches[l], v], dim=1)
            k_rep = k_all.repeat_interleave(C.E_GQA, dim=0)
            v_rep = v_all.repeat_interleave(C.E_GQA, dim=0)
            scores = torch.matmul(q, k_rep.transpose(-1, -2)) + full_mask[None, :, :]
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v_rep).transpose(0, 1).reshape(s_len, 2048)

            o_out = ctx @ lay.w_o
            x = x + _rms_norm_unit(o_out, C.E_RMS_EPS) * gw_att

            mlp_in = _rms_norm_unit(x, C.E_RMS_EPS) * s1_mlp + sh_mlp
            gu = mlp_in @ lay.w_gu
            up, gate = gu[:, : C.E_INTER], gu[:, C.E_INTER :]
            h = F.gelu(gate, approximate="tanh") * up
            d_out = h @ lay.w_down
            x = x + _rms_norm_unit(d_out, C.E_RMS_EPS) * gw_mlp

        s1_fin = mod_tab[step, C.E_L * 6 + 0][None, :]
        sh_fin = mod_tab[step, C.E_L * 6 + 1][None, :]
        h_fin = _rms_norm_unit(x, C.E_RMS_EPS) * s1_fin + sh_fin
        v_t = h_fin @ w.w_action_out + w.b_action_out[None, :]
        x_t = x_t + step_dt * v_t

    return x_t
