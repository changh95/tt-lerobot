# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host parameters, AdaRMS conditioning, and attention inputs for Stage 3A (FINEART_EXPERT, ZERO UMD)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from .pe_host import MASK_NEG

WIDTH = 1024
N_LAYERS = 18
N_STEPS = 16
DH = 256
NH = 8
MLP = 4096


def sinusoid(t: float, dim: int = WIDTH, min_period: float = 4e-3, max_period: float = 4.0) -> torch.Tensor:
    fraction = torch.linspace(0.0, 1.0, dim // 2, dtype=torch.float64)
    period = min_period * (max_period / min_period) ** fraction
    x = (1.0 / period) * 2.0 * math.pi * torch.tensor([t], dtype=torch.float64)[:, None]
    return torch.cat([torch.sin(x), torch.cos(x)], dim=1).float()[0]


@dataclass
class ExpertParams:
    wqkv: List[torch.Tensor]  # [1024, 2560]
    wo: List[torch.Tensor]    # [2048, 1024]
    wug: List[torch.Tensor]   # [1024, 8192] ([up | gate])
    wd: List[torch.Tensor]    # [4096, 1024]
    mods: List[List[Tuple[torch.Tensor, ...]]]  # [step][layer] (si, hi, gi, sp, hp, gp)
    final: List[Tuple[torch.Tensor, torch.Tensor]]  # [step] (sf, hf)
    w_in: torch.Tensor        # [32, 1024]
    b_in: torch.Tensor        # [1024]
    w_out: torch.Tensor       # [1024, 32]
    b_out: torch.Tensor       # [32]
    # Raw conditioning weights kept so dynamic num_steps (N=1, 5, 10) can re-fold AdaRMS cheaply!
    time_mlp_in_w: torch.Tensor
    time_mlp_in_b: torch.Tensor
    time_mlp_out_w: torch.Tensor
    time_mlp_out_b: torch.Tensor
    ln_in_w: List[torch.Tensor]
    ln_in_b: List[torch.Tensor]
    ln_post_w: List[torch.Tensor]
    ln_post_b: List[torch.Tensor]
    ln_final_w: torch.Tensor
    ln_final_b: torch.Tensor
    min_period: float = 4e-3
    max_period: float = 4.0
    eps: float = 1e-6
    dts: Tuple[float, ...] = ()


def euler_times(num_steps: int) -> List[float]:
    return [1.0 - i / num_steps for i in range(num_steps + 1)]


def compute_adarms_schedule(
    params: ExpertParams, num_steps: int
) -> Tuple[Tuple[float, ...], List[List[Tuple[torch.Tensor, ...]]], List[Tuple[torch.Tensor, torch.Tensor]]]:
    ts = euler_times(num_steps)
    dts = tuple(ts[i + 1] - ts[i] for i in range(num_steps))
    mods, final = [], []
    for s in range(num_steps):
        te = sinusoid(ts[s], WIDTH, params.min_period, params.max_period)
        c = F.silu(F.linear(te, params.time_mlp_in_w, params.time_mlp_in_b))
        cond = F.silu(F.linear(c, params.time_mlp_out_w, params.time_mlp_out_b))
        per = []
        for i in range(N_LAYERS):
            mi = F.linear(cond, params.ln_in_w[i], params.ln_in_b[i])
            mp = F.linear(cond, params.ln_post_w[i], params.ln_post_b[i])
            si, hi, gi = mi.chunk(3)
            sp, hp, gp = mp.chunk(3)
            per.append((si, hi, gi, sp, hp, gp))
        mods.append(per)
        mf = F.linear(cond, params.ln_final_w, params.ln_final_b)
        sf, hf, _ = mf.chunk(3)
        final.append((sf, hf))
    return dts, mods, final


def expert_params(
    expert: Dict[str, torch.Tensor],
    proj: Dict[str, torch.Tensor],
    *,
    eps: float = 1e-6,
    num_steps: int = 10,
    min_period: float = 4e-3,
    max_period: float = 4.0,
) -> ExpertParams:
    f = lambda k: expert[k].float()
    wqkv, wo, wug, wd = [], [], [], []
    ln_in_w, ln_in_b, ln_post_w, ln_post_b = [], [], [], []
    for i in range(N_LAYERS):
        p = f"model.layers.{i}."
        wqkv.append(
            torch.cat(
                [
                    f(p + "self_attn.q_proj.weight").T,
                    f(p + "self_attn.k_proj.weight").T,
                    f(p + "self_attn.v_proj.weight").T,
                ],
                dim=1,
            ).contiguous()
        )
        wo.append(f(p + "self_attn.o_proj.weight").T.contiguous())
        wug.append(torch.cat([f(p + "mlp.up_proj.weight"), f(p + "mlp.gate_proj.weight")], dim=0).T.contiguous())
        wd.append(f(p + "mlp.down_proj.weight").T.contiguous())
        ln_in_w.append(f(p + "input_layernorm.dense.weight").contiguous())
        ln_in_b.append(f(p + "input_layernorm.dense.bias").contiguous())
        ln_post_w.append(f(p + "post_attention_layernorm.dense.weight").contiguous())
        ln_post_b.append(f(p + "post_attention_layernorm.dense.bias").contiguous())

    ep = ExpertParams(
        wqkv=wqkv,
        wo=wo,
        wug=wug,
        wd=wd,
        mods=[],
        final=[],
        w_in=proj["action_in_proj.weight"].float().T.contiguous(),
        b_in=proj["action_in_proj.bias"].float().contiguous(),
        w_out=proj["action_out_proj.weight"].float().T.contiguous(),
        b_out=proj["action_out_proj.bias"].float().contiguous(),
        time_mlp_in_w=proj["time_mlp_in.weight"].float().contiguous(),
        time_mlp_in_b=proj["time_mlp_in.bias"].float().contiguous(),
        time_mlp_out_w=proj["time_mlp_out.weight"].float().contiguous(),
        time_mlp_out_b=proj["time_mlp_out.bias"].float().contiguous(),
        ln_in_w=ln_in_w,
        ln_in_b=ln_in_b,
        ln_post_w=ln_post_w,
        ln_post_b=ln_post_b,
        ln_final_w=f("model.norm.dense.weight").contiguous(),
        ln_final_b=f("model.norm.dense.bias").contiguous(),
        min_period=min_period,
        max_period=max_period,
        eps=eps,
        dts=(),
    )
    ep.dts, ep.mods, ep.final = compute_adarms_schedule(ep, num_steps)
    return ep


def fold(w: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """norm(x) * (1 + scale) + shift @ w == r * (x @ w') + c with w' = diag(1 + scale) w, c = shift @ w."""
    return w * (1.0 + scale).reshape(-1, 1), shift.reshape(1, -1) @ w


def precompute_rope_cos_sin(
    head_dim: int = 256, max_seq_len: int = 2048, base: float = 10000.0, bf16_inv_freq: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split-half RoPE tables ``[max_seq_len, head_dim]`` matching FineARTVLAPolicy rotary_emb."""
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    if bf16_inv_freq:
        inv = inv.to(torch.bfloat16).float()
    ang = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv)
    c, s = torch.cos(ang), torch.sin(ang)
    return torch.cat([c, c], dim=1).contiguous(), torch.cat([-s, s], dim=1).contiguous()


def attention_inputs_fineart(
    valid: torch.Tensor,
    *,
    action_horizon: int,
    suffix_rows: int,
    prefix_keys: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    scale: float = 1.0 / 16.0,
) -> Dict[str, torch.Tensor]:
    """Build exact System 1 expert attention mask [1,1,32,P_keys+S] and RoPE tables [1,1,S,256]."""
    v = valid.reshape(-1).bool()
    n_valid = int(v.sum().item())
    total_keys = prefix_keys + suffix_rows
    mask_1d = torch.full((total_keys,), MASK_NEG, dtype=torch.float32)
    mask_1d[: v.numel()] = torch.where(v, 0.0, MASK_NEG)
    mask_1d[prefix_keys : prefix_keys + action_horizon] = 0.0
    exp_mask = mask_1d.reshape(1, 1, 1, total_keys).expand(1, 1, 32, total_keys).contiguous()

    pos = torch.zeros(suffix_rows, dtype=torch.long)
    pos[:action_horizon] = n_valid + torch.arange(action_horizon, dtype=torch.long)
    cosk = cos[pos].reshape(1, 1, suffix_rows, 256).contiguous()
    sink = sin[pos].reshape(1, 1, suffix_rows, 256).contiguous()
    cosq = (cosk * scale).contiguous()
    sinq = (sink * scale).contiguous()
    return {
        "exp_mask": exp_mask,
        "cosq": cosq,
        "sinq": sinq,
        "cosk": cosk,
        "sink": sink,
    }
