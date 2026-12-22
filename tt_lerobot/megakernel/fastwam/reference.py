# SPDX-License-Identifier: Apache-2.0
"""Standalone pure-PyTorch stage-by-stage reference matching the exact folded FastWAM megakernel math."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from . import config as C
from .preprocess import build_action_1d_rope_tables, build_video_3d_rope_tables
from .weights import FastWAMFoldedWeights, VAEResBlockWeights


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.detach().cpu().float().reshape(-1)
    y = b.detach().cpu().float().reshape(-1)
    x = x - x.mean()
    y = y - y.mean()
    return float((x * y).sum() / (x.norm() * y.norm() + 1e-12))


def _vae_rmsnorm(x: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    # x: [H, W, C], gamma: [C]
    c = x.shape[-1]
    xf = x.float()
    rstd = torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True).clamp(min=1e-24)) * (c ** 0.5)
    return (xf * rstd).to(x.dtype) * gamma


def _conv2d_nhwc(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, stride: int = 1, pad_mode: str = "same") -> torch.Tensor:
    # x: [H, W, Cin], w: [Cout, Cin, kh, kw], b: [Cout]
    t = x.permute(2, 0, 1).unsqueeze(0)  # [1, Cin, H, W]
    if pad_mode == "same":
        out = F.conv2d(t, w, b, stride=stride, padding=1)
    elif pad_mode == "down":
        t = F.pad(t, (0, 1, 0, 1))
        out = F.conv2d(t, w, b, stride=2, padding=0)
    else:
        out = F.conv2d(t, w, b, stride=1, padding=0)
    return out[0].permute(1, 2, 0).contiguous()


def _vae_resblock(x: torch.Tensor, rb: VAEResBlockWeights) -> torch.Tensor:
    h = x
    if rb.short_w is not None:
        h = F.linear(x, rb.short_w, rb.short_b)
    y = F.silu(_vae_rmsnorm(x, rb.norm1_g))
    y = _conv2d_nhwc(y, rb.conv1_w, rb.conv1_b, stride=1, pad_mode="same")
    y = F.silu(_vae_rmsnorm(y, rb.norm2_g))
    y = _conv2d_nhwc(y, rb.conv2_w, rb.conv2_b, stride=1, pad_mode="same")
    return y + h


def _avg_down_2d_exact(x: torch.Tensor, factor_t: int, factor_s: int, out_dim: int) -> torch.Tensor:
    """Exact 2D equivalent of WanVAE AvgDown3D at T=1."""
    H, W, Cin = x.shape
    if factor_s == 1 and factor_t == 1 and Cin == out_dim:
        return x
    # Spatial 2x2 average: [H/2, W/2, Cin]
    avg = x.float().reshape(H // 2, 2, W // 2, 2, Cin).mean(dim=(1, 3)).to(x.dtype)
    if factor_t == 1:
        assert Cin == out_dim
        return avg
    # factor_t == 2, out_dim == 2 * Cin: even channels = 0 (zero-padded t=0), odd channels = avg (real t=1)
    assert out_dim == 2 * Cin
    out = torch.zeros(H // 2, W // 2, out_dim, dtype=x.dtype)
    out[:, :, 1::2] = avg
    return out


@torch.no_grad()
def ref_stage1_vae_enc(weights: FastWAMFoldedWeights, pix_patch: torch.Tensor) -> torch.Tensor:
    """Stage 1 reference: ``pix_patch [25088, 32]`` bf16 -> ``video_tokens [98, 3072]`` bf16."""
    v = weights.vae
    x = pix_patch.reshape(C.PATCH_H, C.PATCH_W, 32).to(torch.bfloat16)
    x = _conv2d_nhwc(x, v.conv_in_w, v.conv_in_b, stride=1, pad_mode="same")  # [112, 224, 160]

    for db in v.down_blocks:
        x_copy = x
        for rb in db.resnets:
            x = _vae_resblock(x, rb)
        if db.down_w is not None:
            x = _conv2d_nhwc(x, db.down_w, db.down_b, stride=2, pad_mode="down")
        x = x + _avg_down_2d_exact(x_copy, db.factor_t, db.factor_s, db.out_dim)

    # MidBlock
    x = _vae_resblock(x, v.mid_res0)
    # MidBlock WanAttentionBlock(640) at 14x28 = 392 tokens (1 head)
    H, W, D = x.shape
    xn = _vae_rmsnorm(x, v.mid_attn_norm_g).reshape(H * W, D)
    qkv = xn @ v.mid_attn_qkv_w + v.mid_attn_qkv_b  # [392, 1920]
    q, k, val = qkv.chunk(3, dim=-1)
    scores = q.float() @ k.float().t()  # q already pre-scaled by 1/sqrt(640)!
    attn_out = (F.softmax(scores, dim=-1) @ val.float()).to(torch.bfloat16)
    attn_proj = attn_out @ v.mid_attn_proj_w + v.mid_attn_proj_b
    x = x + attn_proj.reshape(H, W, D)
    x = _vae_resblock(x, v.mid_res1)

    # Head: norm_out -> SiLU -> conv_out -> fused quant_conv + std + patch_embedding
    x = F.silu(_vae_rmsnorm(x, v.norm_out_g))
    x = _conv2d_nhwc(x, v.conv_out_w, v.conv_out_b, stride=1, pad_mode="same")  # [14, 28, 96]

    # Stack 2x2 patches in (dy=0,dx=0), (0,1), (1,0), (1,1) order -> [7, 14, 384]
    p00 = x[0::2, 0::2, :]
    p01 = x[0::2, 1::2, :]
    p10 = x[1::2, 0::2, :]
    p11 = x[1::2, 1::2, :]
    patches = torch.cat([p00, p01, p10, p11], dim=-1).reshape(C.VIDEO_SEQ_LEN, 384)
    tokens = patches @ v.fused_patch_w + v.fused_patch_b  # [98, 3072] bf16
    return tokens


def _wan_ln(x: torch.Tensor, eps: float = 1e-6, w: torch.Tensor | None = None, b: torch.Tensor | None = None) -> torch.Tensor:
    xf = x.float()
    mu = xf.mean(dim=-1, keepdim=True)
    var = ((xf - mu) ** 2).mean(dim=-1, keepdim=True)
    y = (xf - mu) * torch.rsqrt(var + eps)
    if w is not None:
        y = y * w.float() + b.float()
    return y.to(x.dtype)


def _wan_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    y = (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)
    return y * w


def _apply_halfsplit_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [S, 3072] (permuted EO per head), cos/sin: [S, 64]
    S = x.shape[0]
    xh = x.float().view(S, C.V_HEADS, 2, 64)
    e, o = xh[:, :, 0, :], xh[:, :, 1, :]
    c = cos[:S, None, :]
    s = sin[:S, None, :]
    e2 = e * c - o * s
    o2 = e * s + o * c
    return torch.stack([e2, o2], dim=2).reshape(S, C.V_HIDDEN).to(x.dtype)


def _sdpa_24h(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # q: [Sq, 3072] (already scaled by 1/sqrt(128)!), k, v: [Sk, 3072]
    Sq, Sk = q.shape[0], k.shape[0]
    qh = q.float().view(Sq, C.V_HEADS, C.V_HD).permute(1, 0, 2)  # [24, Sq, 128]
    kh = k.float().view(Sk, C.V_HEADS, C.V_HD).permute(1, 0, 2)
    vh = v.float().view(Sk, C.V_HEADS, C.V_HD).permute(1, 0, 2)
    scores = torch.bmm(qh, kh.transpose(1, 2))
    probs = F.softmax(scores, dim=-1)
    out = torch.bmm(probs, vh).permute(1, 0, 2).reshape(Sq, C.V_HIDDEN)
    return out.to(torch.bfloat16)


@torch.no_grad()
def ref_stage2_video_prefill(
    weights: FastWAMFoldedWeights,
    video_tokens: torch.Tensor,  # [98, 3072] bf16
    text_context: torch.Tensor,  # [128, 4096] bf16
    state_norm: torch.Tensor,    # [8] fp32
) -> Dict[str, List[torch.Tensor]]:
    """Stage 2 reference: computes ``K_v[0..29], V_v[0..29]`` and ``K_ac[0..29], V_ac[0..29]``."""
    cos_v, sin_v = build_video_3d_rope_tables()

    # Proprio + context [129, 4096]
    s32 = torch.zeros(1, 32, dtype=torch.bfloat16)
    s32[0, : C.PROPRIO_DIM] = state_norm.to(torch.bfloat16)
    prop_tok = s32 @ weights.proprio_w + weights.proprio_b  # [1, 4096]
    ctx = torch.cat([text_context.to(torch.bfloat16), prop_tok], dim=0)  # [129, 4096]

    v_ctx = F.gelu(ctx @ weights.v_text0_w + weights.v_text0_b, approximate="tanh") @ weights.v_text2_w + weights.v_text2_b
    a_ctx = F.gelu(ctx @ weights.a_text0_w + weights.a_text0_b, approximate="tanh") @ weights.a_text2_w + weights.a_text2_b

    # Precompute 30 Action layers' cross-attention K/V
    k_ac, v_ac = [], []
    for lay in weights.action_layers:
        ka = _wan_rmsnorm(a_ctx @ lay.ca_k_w + lay.ca_k_b, lay.ca_norm_k_w)
        va = a_ctx @ lay.ca_v_w + lay.ca_v_b
        k_ac.append(ka)
        v_ac.append(va)

    # 30 Video layers (0..28 full, 29 K/V only)
    x = video_tokens.to(torch.bfloat16)
    k_v, v_v = [], []
    for l, lay in enumerate(weights.video_layers):
        s1_msa, sh_msa, g_msa, s1_mlp, sh_mlp, g_mlp = [lay.mod_t0[i].to(torch.bfloat16) for i in range(6)]
        xn = _wan_ln(x, C.V_EPS) * s1_msa + sh_msa
        k = _apply_halfsplit_rope(_wan_rmsnorm(xn @ lay.sa_k_w + lay.sa_k_b, lay.sa_norm_k_w), cos_v, sin_v)
        v = xn @ lay.sa_v_w + lay.sa_v_b
        k_v.append(k)
        v_v.append(v)
        if l == C.V_LAYERS - 1:
            break
        q = _apply_halfsplit_rope(_wan_rmsnorm(xn @ lay.sa_q_w + lay.sa_q_b, lay.sa_norm_q_w), cos_v, sin_v)
        sa_out = _sdpa_24h(q, k, v)
        x = x + g_msa * (sa_out @ lay.sa_o_w + lay.sa_o_b)

        xn3 = _wan_ln(x, C.V_EPS, lay.norm3_w, lay.norm3_b)
        cq = _wan_rmsnorm(xn3 @ lay.ca_q_w + lay.ca_q_b, lay.ca_norm_q_w)
        ck = _wan_rmsnorm(v_ctx @ lay.ca_k_w + lay.ca_k_b, lay.ca_norm_k_w)
        cv = v_ctx @ lay.ca_v_w + lay.ca_v_b
        ca_out = _sdpa_24h(cq, ck, cv)
        x = x + (ca_out @ lay.ca_o_w + lay.ca_o_b)

        xn2 = _wan_ln(x, C.V_EPS) * s1_mlp + sh_mlp
        h = F.gelu(xn2 @ lay.ffn0_w + lay.ffn0_b, approximate="tanh")
        x = x + g_mlp * (h @ lay.ffn2_w + lay.ffn2_b)

    return {"k_v": k_v, "v_v": v_v, "k_ac": k_ac, "v_ac": v_ac, "v_ctx": [v_ctx], "a_ctx": [a_ctx]}


@torch.no_grad()
def ref_stage3_action_loop(
    weights: FastWAMFoldedWeights,
    k_v: List[torch.Tensor],
    v_v: List[torch.Tensor],
    k_ac: List[torch.Tensor],
    v_ac: List[torch.Tensor],
    noise_32: torch.Tensor,  # [32, 32] fp32
    *,
    num_steps: int = C.DEFAULT_NUM_STEPS,
    sigma_shift: float = C.DEFAULT_SIGMA_SHIFT,
) -> torch.Tensor:
    """Stage 3 reference: 30L ActionDiT x N Euler steps -> ``[32, 7]`` fp32 normalized actions."""
    cos_a, sin_a = build_action_1d_rope_tables()
    step_mod, deltas = weights.precompute_action_step_mod(num_steps, sigma_shift)

    xt = noise_32[:, : C.ACTION_DIM].to(torch.bfloat16).clone()  # [32, 7]
    for s in range(num_steps):
        xt32 = torch.zeros(C.ACTION_HORIZON, 32, dtype=torch.bfloat16)
        xt32[:, : C.ACTION_DIM] = xt
        x = xt32 @ weights.a_enc_w + weights.a_enc_b  # [32, 1024]

        for l, lay in enumerate(weights.action_layers):
            s1_msa, sh_msa, g_msa, s1_mlp, sh_mlp, g_mlp = [step_mod[s, l, i].to(torch.bfloat16) for i in range(6)]
            xn = _wan_ln(x, C.A_EPS) * s1_msa + sh_msa
            q = _apply_halfsplit_rope(_wan_rmsnorm(xn @ lay.sa_q_w + lay.sa_q_b, lay.sa_norm_q_w), cos_a, sin_a)
            k = _apply_halfsplit_rope(_wan_rmsnorm(xn @ lay.sa_k_w + lay.sa_k_b, lay.sa_norm_k_w), cos_a, sin_a)
            v = xn @ lay.sa_v_w + lay.sa_v_b
            k_cat = torch.cat([k_v[l], k], dim=0)  # [130, 3072]
            v_cat = torch.cat([v_v[l], v], dim=0)
            sa_out = _sdpa_24h(q, k_cat, v_cat)
            x = x + g_msa * (sa_out @ lay.sa_o_w + lay.sa_o_b)

            xn3 = _wan_ln(x, C.A_EPS, lay.norm3_w, lay.norm3_b)
            cq = _wan_rmsnorm(xn3 @ lay.ca_q_w + lay.ca_q_b, lay.ca_norm_q_w)
            ca_out = _sdpa_24h(cq, k_ac[l], v_ac[l])
            x = x + (ca_out @ lay.ca_o_w + lay.ca_o_b)

            xn2 = _wan_ln(x, C.A_EPS) * s1_mlp + sh_mlp
            h = F.gelu(xn2 @ lay.ffn0_w + lay.ffn0_b, approximate="tanh")
            x = x + g_mlp * (h @ lay.ffn2_w + lay.ffn2_b)

        v_pred = (x @ weights.a_head_w + weights.a_head_b)[:, : C.ACTION_DIM]
        xt = xt + v_pred * deltas[s].to(torch.bfloat16)

    return xt.float()
