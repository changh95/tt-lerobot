"""Pure-PyTorch stage-by-stage reference of the exact SmolVLA folded decomposition.

Serves as the CPU golden oracle for verifying Stage 1 (SMOL_VISION), Stage 2 (SMOL_PREFIX),
Stage 3 (SMOL_EXPERT), and End-to-End outputs against Blackhole Chip 2.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from . import config as C
from .weights import SmolVLAFoldedWeights


def _rms_norm_no_affine(x: torch.Tensor, dim_denom: float, eps: float) -> torch.Tensor:
    inv_r = torch.rsqrt((x * x).sum(dim=-1, keepdim=True) / dim_denom + eps)
    return x * inv_r


def _apply_rope_tables(x_b_l_h_d: torch.Tensor, cos_l_d: torch.Tensor, sin_signed_l_d: torch.Tensor) -> torch.Tensor:
    """Split-half RoPE matching the Blackhole kernel's signed-sin formulation."""
    d_half = x_b_l_h_d.shape[-1] // 2
    x0 = x_b_l_h_d[..., :d_half]
    x1 = x_b_l_h_d[..., d_half:]
    c0 = cos_l_d[:, None, :d_half]
    c1 = cos_l_d[:, None, d_half:]
    s0 = sin_signed_l_d[:, None, :d_half]  # -sin
    s1 = sin_signed_l_d[:, None, d_half:]  # +sin
    o0 = x0 * c0 + x1 * s0
    o1 = x1 * c1 + x0 * s1
    return torch.cat([o0, o1], dim=-1)


@torch.no_grad()
def reference_stage1_vision(w: SmolVLAFoldedWeights, im2col_cams: torch.Tensor) -> torch.Tensor:
    """Stage 1 golden: ``im2col_cams [num_cams * 1024, 768]`` -> ``X_V_img [num_cams * 64, 960]`` fp32."""
    n_cams = im2col_cams.shape[0] // C.PATCHES_PER_CAM
    outs = []
    for c in range(n_cams):
        imp = im2col_cams[c * C.PATCHES_PER_CAM : (c + 1) * C.PATCHES_PER_CAM].float()
        x = imp @ w.w_patch + w.pos_plus_b_patch
        for lay in w.siglip_layers:
            # LN1 (no affine; folded into w_qkv/b_qkv)
            mu = x.mean(dim=-1, keepdim=True)
            var = ((x - mu) ** 2).mean(dim=-1, keepdim=True)
            xn = (x - mu) * torch.rsqrt(var + C.S_LN_EPS)
            qkv = xn @ lay.w_qkv + lay.b_qkv
            q = qkv[:, :768].reshape(C.PATCHES_PER_CAM, C.S_HEADS, 64).transpose(0, 1)
            k = qkv[:, 768:1536].reshape(C.PATCHES_PER_CAM, C.S_HEADS, 64).transpose(0, 1)
            v = qkv[:, 1536:].reshape(C.PATCHES_PER_CAM, C.S_HEADS, 64).transpose(0, 1)
            # Note: q is ALREADY scaled by 1/8!
            scores = q @ k.transpose(-2, -1)
            probs = F.softmax(scores, dim=-1)
            ctx = (probs @ v).transpose(0, 1).reshape(C.PATCHES_PER_CAM, 768)
            x = x + ctx @ lay.w_o + lay.b_o

            mu2 = x.mean(dim=-1, keepdim=True)
            var2 = ((x - mu2) ** 2).mean(dim=-1, keepdim=True)
            xn2 = (x - mu2) * torch.rsqrt(var2 + C.S_LN_EPS)
            h = F.gelu(xn2 @ lay.w_fc1 + lay.b_fc1, approximate="tanh")
            x = x + h @ lay.w_fc2 + lay.b_fc2

        mup = x.mean(dim=-1, keepdim=True)
        varp = ((x - mup) ** 2).mean(dim=-1, keepdim=True)
        xp = (x - mup) * torch.rsqrt(varp + C.S_LN_EPS)
        # 4x4 pixel shuffle
        sh = (
            xp.view(32, 32, 768)
            .view(32, 8, 4 * 768)
            .permute(1, 0, 2)
            .reshape(8, 8, 16 * 768)
            .permute(1, 0, 2)
            .reshape(64, 12288)
        )
        outs.append(sh @ w.w_conn + w.b_conn)
    return torch.cat(outs, dim=0)


@torch.no_grad()
def reference_stage2_prefix(
    w: SmolVLAFoldedWeights,
    x_v_img: torch.Tensor,
    prefix_inputs: Dict[str, torch.Tensor],
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Stage 2 golden: returns 16 ``(K_cache[l], V_cache[l])`` each ``[P, 320]`` fp32 (odd layers pre-projected!)."""
    toks = prefix_inputs["tokens"].reshape(-1).long()
    prompt_bucket = toks.numel()
    le = w.embed_tokens[toks].float() * C.V_EMB_SCALE
    # Overwrite last row (state slot) with state_proj
    st_2t = prefix_inputs["state_2t"].float()
    st_row = (st_2t[31:32, :] @ w.w_state_2t)[0]
    le[prompt_bucket - 1] = st_row

    x = torch.cat([x_v_img.float(), le], dim=0)  # [P, 960]
    p = x.shape[0]
    mask_2d = prefix_inputs["prefix_mask_2d"].float()
    cos_p = prefix_inputs["cos_prefix"].float()
    sin_p = prefix_inputs["sin_prefix"].float()

    k_caches: List[torch.Tensor] = []
    v_caches: List[torch.Tensor] = []
    for l in range(C.V_L):
        lay = w.vlm_layers[l]
        xn = _rms_norm_no_affine(x, float(C.V_HIDDEN), C.V_RMS_EPS)
        qkv = xn @ lay.w_qkv  # [P, 1600]
        q = _apply_rope_tables(qkv[:, :960].reshape(p, C.V_HQ, 64), cos_p, sin_p)
        k = _apply_rope_tables(qkv[:, 960:1280].reshape(p, C.V_HKV, 64), cos_p, sin_p)
        v = qkv[:, 1280:].reshape(p, C.V_HKV, 64)

        k_flat = k.reshape(p, 320)
        v_flat = v.reshape(p, 320)
        if l % 2 == 1:
            k_caches.append(k_flat @ lay.w_cross_k)
            v_caches.append(v_flat @ lay.w_cross_v)
        else:
            k_caches.append(k_flat)
            v_caches.append(v_flat)

        if l == C.V_L - 1:
            break

        kr = k.repeat_interleave(C.V_GQA, dim=1).transpose(0, 1)  # [15, P, 64]
        vr = v.repeat_interleave(C.V_GQA, dim=1).transpose(0, 1)
        scores = q.transpose(0, 1) @ kr.transpose(-2, -1) + mask_2d[None, :, :]
        ctx = (F.softmax(scores, dim=-1) @ vr).transpose(0, 1).reshape(p, 960)
        x = x + ctx @ lay.w_o

        xn2 = _rms_norm_no_affine(x, float(C.V_HIDDEN), C.V_RMS_EPS)
        ug = xn2 @ lay.w_gu
        up = ug[:, :2560]
        gate = ug[:, 2560:]
        x = x + (F.silu(gate) * up) @ lay.w_down

    return k_caches, v_caches


@torch.no_grad()
def reference_stage3_expert(
    w: SmolVLAFoldedWeights,
    k_caches: List[torch.Tensor],
    v_caches: List[torch.Tensor],
    exp_prefix_mask: torch.Tensor,
    expert_inputs: Dict[str, torch.Tensor],
    *,
    num_steps: int = 10,
    dt: float = -0.1,
) -> torch.Tensor:
    """Stage 3 golden: returns ``x_0 [S, 32]`` fp32."""
    p = k_caches[0].shape[0]
    s_rows = expert_inputs["noise"].shape[0]
    cos_even = expert_inputs["cos_even"].float()
    sin_even = expert_inputs["sin_even"].float()
    cos_odd = expert_inputs["cos_odd"].float()
    sin_odd = expert_inputs["sin_odd"].float()
    pmask_1d = exp_prefix_mask[0, :p].float()  # [P]
    smask_2d = expert_inputs["suffix_mask_2d"].float()  # [S, S]
    even_mask = torch.cat([pmask_1d[None, :].expand(s_rows, p), smask_2d], dim=1)  # [S, P+S]
    odd_mask = pmask_1d[None, :].expand(s_rows, p)  # [S, P]

    step_biases = w.step_fused_biases(num_steps, dt)
    xt = expert_inputs["noise"].float().clone()

    for step in range(num_steps):
        h1 = F.silu(xt @ w.w_fused_in + step_biases[step : step + 1, :])
        # Zero padded tail 720..735 explicitly (matches kernel's zeroed weight cols)
        h1[:, C.E_HIDDEN_RAW :] = 0.0
        x = h1 @ w.w_mlp_out + w.b_mlp_out[None, :]
        x[:, C.E_HIDDEN_RAW :] = 0.0

        for l in range(C.E_L):
            lay = w.expert_layers[l]
            xn = _rms_norm_no_affine(x, float(C.E_HIDDEN_RAW), C.E_RMS_EPS)
            if not lay.is_cross:
                qkv = xn @ lay.w_qkv
                q = _apply_rope_tables(qkv[:, :960].reshape(s_rows, C.E_HQ, 64), cos_even, sin_even)
                ks = _apply_rope_tables(qkv[:, 960:1280].reshape(s_rows, C.E_HKV, 64), cos_even, sin_even)
                vs = qkv[:, 1280:].reshape(s_rows, C.E_HKV, 64)
                kf = torch.cat([k_caches[l].reshape(p, C.E_HKV, 64), ks], dim=0)
                vf = torch.cat([v_caches[l].reshape(p, C.E_HKV, 64), vs], dim=0)
                mask = even_mask
            else:
                q = _apply_rope_tables((xn @ lay.w_qkv).reshape(s_rows, C.E_HQ, 64), cos_odd, sin_odd)
                kf = k_caches[l].reshape(p, C.E_HKV, 64)
                vf = v_caches[l].reshape(p, C.E_HKV, 64)
                mask = odd_mask

            kr = kf.repeat_interleave(C.E_GQA, dim=1).transpose(0, 1)
            vr = vf.repeat_interleave(C.E_GQA, dim=1).transpose(0, 1)
            scores = q.transpose(0, 1) @ kr.transpose(-2, -1) + mask[None, :, :]
            ctx = (F.softmax(scores, dim=-1) @ vr).transpose(0, 1).reshape(s_rows, 960)
            x = x + ctx @ lay.w_o
            x[:, C.E_HIDDEN_RAW :] = 0.0

            xn2 = _rms_norm_no_affine(x, float(C.E_HIDDEN_RAW), C.E_RMS_EPS)
            ug = xn2 @ lay.w_gu
            up = ug[:, :2048]
            gate = ug[:, 2048:]
            x = x + (F.silu(gate) * up) @ lay.w_down
            x[:, C.E_HIDDEN_RAW :] = 0.0

        xf = _rms_norm_no_affine(x, float(C.E_HIDDEN_RAW), C.E_RMS_EPS)
        vt = xf @ w.w_action_out_folded + w.b_action_out[None, :]
        xt = xt + dt * vt

    return xt
