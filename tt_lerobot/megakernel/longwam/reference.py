# SPDX-License-Identifier: Apache-2.0
"""Standalone pure-PyTorch 4-stage reference matching the exact folded Long-WAM megakernel math."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from . import config as C
from .preprocess import build_action_1d_rope_tables, build_video_3d_rope_tables
from .weights import LongWAMFoldedWeights, VAE3DResBlockWeights


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.detach().cpu().float().reshape(-1)
    y = b.detach().cpu().float().reshape(-1)
    x = x - x.mean()
    y = y - y.mean()
    return float((x * y).sum() / (x.norm() * y.norm() + 1e-12))


def _vae_rmsnorm_3d(x: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    # x: [T, H, W, C], gamma: [C]
    c = x.shape[-1]
    xf = x.float()
    rstd = torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True).clamp(min=1e-24)) * (c**0.5)
    return (xf * rstd).to(x.dtype) * gamma


def _causal_conv3d_thwc(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # x: [T, H, W, Cin], w: [Cout, Cin, 3, 3, 3], b: [Cout]
    t = x.permute(3, 0, 1, 2).unsqueeze(0)  # [1, Cin, T, H, W]
    t = F.pad(t, (1, 1, 1, 1, 2, 0))
    out = F.conv3d(t, w, b)
    return out[0].permute(1, 2, 3, 0).contiguous()


def _spatial_down_thwc(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # x: [T, H, W, C], w: [C, C, 3, 3]
    t = x.permute(0, 3, 1, 2)  # [T, C, H, W]
    t = F.pad(t, (0, 1, 0, 1))
    out = F.conv2d(t, w, b, stride=2)
    return out.permute(0, 2, 3, 1).contiguous()


def _time_down_thwc(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # x: [T, H, W, C] (T=13 or 7), w: [C, C, 3], b: [C]
    # out[0] = x[0]; out[1:] = conv1d_time(x, stride=2)
    t = x.permute(3, 0, 1, 2).unsqueeze(0)  # [1, C, T, H, W]
    w5 = w[:, :, :, None, None]
    rest = F.conv3d(t, w5, b, stride=(2, 1, 1))
    out = torch.cat([t[:, :, :1], rest], dim=2)
    return out[0].permute(1, 2, 3, 0).contiguous()


def _vae_resblock_3d(x: torch.Tensor, rb: VAE3DResBlockWeights) -> torch.Tensor:
    h = F.linear(x, rb.short_w, rb.short_b) if rb.short_w is not None else x
    y = F.silu(_vae_rmsnorm_3d(x, rb.norm1_g))
    y = _causal_conv3d_thwc(y, rb.conv1_w, rb.conv1_b)
    y = F.silu(_vae_rmsnorm_3d(y, rb.norm2_g))
    y = _causal_conv3d_thwc(y, rb.conv2_w, rb.conv2_b)
    return y + h


def _avg_down_3d_thwc(x: torch.Tensor, ft: int, fs: int, out_c: int) -> torch.Tensor:
    # x: [T, H, W, Cin]
    if ft == 1 and fs == 1:
        return x
    T, H, W, Cin = x.shape
    sp = x.float().view(T, H // 2, 2, W // 2, 2, Cin).mean(dim=(2, 4)).to(x.dtype)
    if ft == 1:
        return sp
    Tout = (T + 1) // 2
    out = torch.zeros(Tout, H // 2, W // 2, out_c, dtype=x.dtype)
    out[0, :, :, 1::2] = sp[0]
    out[1:, :, :, 0::2] = sp[1::2]
    out[1:, :, :, 1::2] = sp[2::2]
    return out


@torch.no_grad()
def ref_stage1_vae_enc(weights: LongWAMFoldedWeights, pix_patch_13: torch.Tensor) -> torch.Tensor:
    """Stage 1 reference: ``pix_patch_13 [13 * 25088, 32]`` bf16 -> ``clean_tokens [392, 3072]`` bf16."""
    v = weights.vae
    x = pix_patch_13.reshape(C.VAE_IN_FRAMES, C.PATCH_H, C.PATCH_W, 32).to(torch.bfloat16)
    x = _causal_conv3d_thwc(x, v.conv_in_w, v.conv_in_b)  # [13, 112, 224, 160]

    for db in v.down_blocks:
        xc = x
        for rb in db.resnets:
            x = _vae_resblock_3d(x, rb)
        if db.down_w is not None:
            x = _spatial_down_thwc(x, db.down_w, db.down_b)
        if db.time_w is not None:
            x = _time_down_thwc(x, db.time_w, db.time_b)
        x = x + _avg_down_3d_thwc(xc, db.factor_t, db.factor_s, db.out_dim)

    # MidBlock at [4, 14, 28, 640]
    x = _vae_resblock_3d(x, v.mid_res0)
    T, H, W, D = x.shape
    xn = _vae_rmsnorm_3d(x, v.mid_attn_norm_g).reshape(T, H * W, D)
    attn_outs = []
    for t_i in range(T):
        qkv = xn[t_i] @ v.mid_attn_qkv_w + v.mid_attn_qkv_b  # [392, 1920]
        q, k, val = qkv.chunk(3, dim=-1)
        scores = q.float() @ k.float().t()
        ao = (F.softmax(scores, dim=-1) @ val.float()).to(torch.bfloat16)
        attn_outs.append(ao @ v.mid_attn_proj_w + v.mid_attn_proj_b)
    x = x + torch.stack(attn_outs, dim=0).reshape(T, H, W, D)
    x = _vae_resblock_3d(x, v.mid_res1)

    # Head: norm_out -> SiLU -> conv_out -> fused quant_conv + std + patch_embedding
    x = F.silu(_vae_rmsnorm_3d(x, v.norm_out_g))
    x = _causal_conv3d_thwc(x, v.conv_out_w, v.conv_out_b)  # [4, 14, 28, 96]

    p00 = x[:, 0::2, 0::2, :]
    p01 = x[:, 0::2, 1::2, :]
    p10 = x[:, 1::2, 0::2, :]
    p11 = x[:, 1::2, 1::2, :]
    patches = torch.cat([p00, p01, p10, p11], dim=-1).reshape(C.CLEAN_TOKENS, 384)
    tokens = patches @ v.fused_patch_w + v.fused_patch_b  # [392, 3072] bf16
    return tokens


def _wan_ln(x: torch.Tensor, eps: float = 1e-6, w: Optional[torch.Tensor] = None, b: Optional[torch.Tensor] = None) -> torch.Tensor:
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
    S = x.shape[0]
    xh = x.float().view(S, C.V_HEADS, 2, 64)
    e, o = xh[:, :, 0, :], xh[:, :, 1, :]
    c = cos[:S, None, :]
    s = sin[:S, None, :]
    e2 = e * c - o * s
    o2 = e * s + o * c
    return torch.stack([e2, o2], dim=2).reshape(S, C.V_HIDDEN).to(x.dtype)


def _sdpa_24h(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    Sq, Sk = q.shape[0], k.shape[0]
    qh = q.float().view(Sq, C.V_HEADS, C.V_HD).permute(1, 0, 2)
    kh = k.float().view(Sk, C.V_HEADS, C.V_HD).permute(1, 0, 2)
    vh = v.float().view(Sk, C.V_HEADS, C.V_HD).permute(1, 0, 2)
    scores = torch.bmm(qh, kh.transpose(1, 2))
    if mask is not None:
        scores = scores + mask.float().unsqueeze(0)
    probs = F.softmax(scores, dim=-1)
    out = torch.bmm(probs, vh).permute(1, 0, 2).reshape(Sq, C.V_HIDDEN)
    return out.to(torch.bfloat16)


@torch.no_grad()
def ref_stage2_clean_prefill(
    weights: LongWAMFoldedWeights,
    clean_tokens: torch.Tensor,  # [392, 3072] bf16
    text_context: torch.Tensor,  # [128, 4096] bf16
    state_norm: torch.Tensor,    # [8] fp32
) -> Dict[str, List[torch.Tensor]]:
    """Stage 2 reference: Context + 30L Video/Action Cross-KV + 30L Clean Causal Video DiT Prefill."""
    cos_c, sin_c, _, _ = build_video_3d_rope_tables()

    # Proprio + context [129, 4096]
    s32 = torch.zeros(1, 32, dtype=torch.bfloat16)
    s32[0, : C.PROPRIO_DIM] = state_norm.to(torch.bfloat16)
    prop_tok = s32 @ weights.proprio_w + weights.proprio_b
    ctx = torch.cat([text_context.to(torch.bfloat16), prop_tok], dim=0)  # [129, 4096]

    v_ctx = F.gelu(ctx @ weights.v_text0_w + weights.v_text0_b, approximate="tanh") @ weights.v_text2_w + weights.v_text2_b
    a_ctx = F.gelu(ctx @ weights.a_text0_w + weights.a_text0_b, approximate="tanh") @ weights.a_text2_w + weights.a_text2_b

    # Precompute 30L Video Cross-KV & 30L Action Cross-KV
    k_vc, v_vc, k_ac, v_ac = [], [], [], []
    for vlay, alay in zip(weights.video_layers, weights.action_layers):
        k_vc.append(_wan_rmsnorm(v_ctx @ vlay.ca_k_w + vlay.ca_k_b, vlay.ca_norm_k_w))
        v_vc.append(v_ctx @ vlay.ca_v_w + vlay.ca_v_b)
        k_ac.append(_wan_rmsnorm(a_ctx @ alay.ca_k_w + alay.ca_k_b, alay.ca_norm_k_w))
        v_ac.append(a_ctx @ alay.ca_v_w + alay.ca_v_b)

    # Exact block-causal mask over 4 clean frames (392 tokens)
    fids = torch.arange(C.CLEAN_TOKENS) // C.TOKENS_PER_FRAME
    clean_mask = torch.where(fids[:, None] >= fids[None, :], 0.0, C.MASK_NEG)

    x = clean_tokens.to(torch.bfloat16)
    k_clean, v_clean = [], []
    for l, lay in enumerate(weights.video_layers):
        s1_msa, sh_msa, g_msa, s1_mlp, sh_mlp, g_mlp = [lay.mod_t0[i].to(torch.bfloat16) for i in range(6)]
        xn = _wan_ln(x, C.V_EPS) * s1_msa + sh_msa
        k = _apply_halfsplit_rope(_wan_rmsnorm(xn @ lay.sa_k_w + lay.sa_k_b, lay.sa_norm_k_w), cos_c, sin_c)
        v = xn @ lay.sa_v_w + lay.sa_v_b
        k_clean.append(k)
        v_clean.append(v)
        if l == C.V_LAYERS - 1:
            break
        q = _apply_halfsplit_rope(_wan_rmsnorm(xn @ lay.sa_q_w + lay.sa_q_b, lay.sa_norm_q_w), cos_c, sin_c)
        sa_out = _sdpa_24h(q, k, v, mask=clean_mask)
        x = x + g_msa * (sa_out @ lay.sa_o_w + lay.sa_o_b)

        xn2 = _wan_ln(x, C.V_EPS, lay.norm2_w, lay.norm2_b)
        cq = _wan_rmsnorm(xn2 @ lay.ca_q_w + lay.ca_q_b, lay.ca_norm_q_w)
        ca_out = _sdpa_24h(cq, k_vc[l], v_vc[l])
        x = x + (ca_out @ lay.ca_o_w + lay.ca_o_b)

        xn3 = _wan_ln(x, C.V_EPS) * s1_mlp + sh_mlp
        h = F.gelu(xn3 @ lay.ffn0_w + lay.ffn0_b, approximate="tanh")
        x = x + g_mlp * (h @ lay.ffn2_w + lay.ffn2_b)

    return {
        "k_clean": k_clean,
        "v_clean": v_clean,
        "k_vc": k_vc,
        "v_vc": v_vc,
        "k_ac": k_ac,
        "v_ac": v_ac,
    }


@torch.no_grad()
def ref_stage3_video_imagine(
    weights: LongWAMFoldedWeights,
    k_clean: List[torch.Tensor],
    v_clean: List[torch.Tensor],
    k_vc: List[torch.Tensor],
    v_vc: List[torch.Tensor],
    future_tok_init: torch.Tensor,  # [224, 192] fp32 (first 196 rows valid)
    *,
    imagine_steps: int = C.DEFAULT_IMAGINE_STEPS,
    imagine_sigma: float = C.DEFAULT_IMAGINE_SIGMA,
    flow_shift: float = C.DEFAULT_FLOW_SHIFT,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor]:
    """Stage 3 reference: Future 2 frames (196 tok) x imagine_steps Euler loop + final imagine_sigma KV cache pass."""
    _, _, cos_f, sin_f = build_video_3d_rope_tables()
    block_mod, out_mod, deltas = weights.precompute_video_imagine_mod(imagine_steps, imagine_sigma, flow_shift)

    # Exact future causal mask: [196, 392 + 196 = 588]
    fut_mask = torch.zeros(C.FUTURE_TOKENS, C.CLEAN_TOKENS + C.FUTURE_TOKENS, dtype=torch.float32)
    fq = torch.arange(C.FUTURE_TOKENS) // C.TOKENS_PER_FRAME
    fk = torch.arange(C.FUTURE_TOKENS) // C.TOKENS_PER_FRAME
    fut_mask[:, C.CLEAN_TOKENS :] = torch.where(fq[:, None] >= fk[None, :], 0.0, C.MASK_NEG)

    xt = future_tok_init[: C.FUTURE_TOKENS].to(torch.bfloat16).clone()  # [196, 192]
    k_fut_out: List[torch.Tensor] = []
    v_fut_out: List[torch.Tensor] = []

    for s in range(imagine_steps + 1):
        is_cache_pass = s == imagine_steps
        x = xt @ weights.v_patch_w + weights.v_patch_b  # [196, 3072]

        for l, lay in enumerate(weights.video_layers):
            s1_msa, sh_msa, g_msa, s1_mlp, sh_mlp, g_mlp = [block_mod[s, l, i].to(torch.bfloat16) for i in range(6)]
            xn = _wan_ln(x, C.V_EPS) * s1_msa + sh_msa
            k = _apply_halfsplit_rope(_wan_rmsnorm(xn @ lay.sa_k_w + lay.sa_k_b, lay.sa_norm_k_w), cos_f, sin_f)
            v = xn @ lay.sa_v_w + lay.sa_v_b
            if is_cache_pass:
                k_fut_out.append(k)
                v_fut_out.append(v)
                if l == C.V_LAYERS - 1:
                    break
            q = _apply_halfsplit_rope(_wan_rmsnorm(xn @ lay.sa_q_w + lay.sa_q_b, lay.sa_norm_q_w), cos_f, sin_f)
            k_cat = torch.cat([k_clean[l], k], dim=0)  # [588, 3072]
            v_cat = torch.cat([v_clean[l], v], dim=0)
            sa_out = _sdpa_24h(q, k_cat, v_cat, mask=fut_mask)
            x = x + g_msa * (sa_out @ lay.sa_o_w + lay.sa_o_b)

            xn2 = _wan_ln(x, C.V_EPS, lay.norm2_w, lay.norm2_b)
            cq = _wan_rmsnorm(xn2 @ lay.ca_q_w + lay.ca_q_b, lay.ca_norm_q_w)
            ca_out = _sdpa_24h(cq, k_vc[l], v_vc[l])
            x = x + (ca_out @ lay.ca_o_w + lay.ca_o_b)

            xn3 = _wan_ln(x, C.V_EPS) * s1_mlp + sh_mlp
            h = F.gelu(xn3 @ lay.ffn0_w + lay.ffn0_b, approximate="tanh")
            x = x + g_mlp * (h @ lay.ffn2_w + lay.ffn2_b)

        if not is_cache_pass:
            s1_out = out_mod[s, 0].to(torch.bfloat16)
            sh_out = out_mod[s, 1].to(torch.bfloat16)
            xo = _wan_ln(x, C.V_EPS) * s1_out + sh_out
            v_pred = xo @ weights.v_proj_out_w + weights.v_proj_out_b  # [196, 192]
            xt = xt + deltas[s].to(torch.bfloat16) * v_pred

    return k_fut_out, v_fut_out, xt.float()


@torch.no_grad()
def ref_stage4_action_loop(
    weights: LongWAMFoldedWeights,
    k_clean: List[torch.Tensor],
    v_clean: List[torch.Tensor],
    k_fut: List[torch.Tensor],
    v_fut: List[torch.Tensor],
    k_ac: List[torch.Tensor],
    v_ac: List[torch.Tensor],
    noise_96: torch.Tensor,  # [96, 32] fp32 (first 80 rows valid)
    *,
    num_steps: int = C.DEFAULT_NUM_STEPS,
    flow_shift: float = C.DEFAULT_FLOW_SHIFT,
) -> torch.Tensor:
    """Stage 4 reference: 30L ActionExpert (80 tokens) x N Euler steps -> ``[80, 7]`` fp32 normalized actions."""
    cos_a, sin_a = build_action_1d_rope_tables()
    step_mod, deltas = weights.precompute_action_step_mod(num_steps, flow_shift)

    xt = noise_96[: C.ACTION_HORIZON, : C.ACTION_DIM].to(torch.bfloat16).clone()  # [80, 7]
    for s in range(num_steps):
        xt32 = torch.zeros(C.ACTION_HORIZON, 32, dtype=torch.bfloat16)
        xt32[:, : C.ACTION_DIM] = xt
        x = xt32 @ weights.a_enc_w + weights.a_enc_b  # [80, 1024]

        for l, lay in enumerate(weights.action_layers):
            s1_msa, sh_msa, g_msa, s1_mlp, sh_mlp, g_mlp = [step_mod[s, l, i].to(torch.bfloat16) for i in range(6)]
            xn = _wan_ln(x, C.A_EPS) * s1_msa + sh_msa
            q = _apply_halfsplit_rope(_wan_rmsnorm(xn @ lay.sa_q_w + lay.sa_q_b, lay.sa_norm_q_w), cos_a, sin_a)
            k = _apply_halfsplit_rope(_wan_rmsnorm(xn @ lay.sa_k_w + lay.sa_k_b, lay.sa_norm_k_w), cos_a, sin_a)
            v = xn @ lay.sa_v_w + lay.sa_v_b
            k_cat = torch.cat([k_clean[l], k_fut[l], k], dim=0)  # [668, 3072]
            v_cat = torch.cat([v_clean[l], v_fut[l], v], dim=0)
            sa_out = _sdpa_24h(q, k_cat, v_cat)
            x = x + g_msa * (sa_out @ lay.sa_o_w + lay.sa_o_b)

            xn2 = _wan_ln(x, C.A_EPS, lay.norm2_w, lay.norm2_b)
            cq = _wan_rmsnorm(xn2 @ lay.ca_q_w + lay.ca_q_b, lay.ca_norm_q_w)
            ca_out = _sdpa_24h(cq, k_ac[l], v_ac[l])
            x = x + (ca_out @ lay.ca_o_w + lay.ca_o_b)

            xn3 = _wan_ln(x, C.A_EPS) * s1_mlp + sh_mlp
            h = F.gelu(xn3 @ lay.ffn0_w + lay.ffn0_b, approximate="tanh")
            x = x + g_mlp * (h @ lay.ffn2_w + lay.ffn2_b)

        v_pred = (x @ weights.a_head_w + weights.a_head_b)[:, : C.ACTION_DIM]
        xt = xt + v_pred * deltas[s].to(torch.bfloat16)

    return xt.float()
