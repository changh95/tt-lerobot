# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host (torch) model of the pi0 expert megakernel (Stage 3: PI0_EXPERT).

Implements:
  - ``pi0_expert_params(cat)``: builds the step-invariant 18-layer Gemma-300M weights (with standard
    GemmaRMSNorm ``1 + weight`` folded in) and the algebraically exact fused suffix embedding
    ``W_fused_in = W_in @ W_at1_act``, ``b_fused_in(t_s) = b_in @ W_at1_act + time_emb(t_s) @ W_at1_time + b_at1``.
  - ``attention_inputs_pi0(...)``: exact 2D causal-block state/action mask ``[1, 1, S, P' + S]``
    where row 0 (state) attends ONLY ``[valid prefix, row 0]`` and rows ``1..H`` (actions) attend
    ``[valid prefix, row 0, rows 1..H]``, plus RoPE tables at ``n_valid + [0, S)``.
  - ``loop_reference`` & ``loop_decomposed``: pure-PyTorch reference and kernel-decomposed loops for CPU signoff.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

WIDTH = 1024
N_LAYERS = 18
N_STEPS = 16
DH = 256
NH = 8
MLP = 4096
TILE = 32
MASK_NEG = -30000.0


def sinusoid(t: float, dim: int = WIDTH, min_period: float = 4e-3, max_period: float = 4.0) -> torch.Tensor:
    """Exact OpenPI / LeRobot ``create_sinusoidal_pos_embedding`` for one scalar timestep (fp64)."""
    fraction = torch.linspace(0.0, 1.0, dim // 2, dtype=torch.float64)
    period = min_period * (max_period / min_period) ** fraction
    x = (1.0 / period) * 2.0 * math.pi * torch.tensor([float(t)], dtype=torch.float64)[:, None]
    return torch.cat([torch.sin(x), torch.cos(x)], dim=1)[0]  # float64 [dim]


def euler_times(num_steps: int) -> List[float]:
    return [1.0 - i / float(num_steps) for i in range(num_steps + 1)]


@dataclass
class PI0ExpertParams:
    # Step-invariant 18-layer Gemma-300M weights (input-major [K, N], RMSNorm 1+w ALREADY folded into wqkv/wug/w_out)
    wqkv: List[torch.Tensor]  # 18 x [1024, 2560] (folded with 1 + input_layernorm.weight)
    wo: List[torch.Tensor]  # 18 x [2048, 1024]
    wug: List[torch.Tensor]  # 18 x [1024, 8192] ([up | gate], folded with 1 + post_attention_layernorm.weight)
    wd: List[torch.Tensor]  # 18 x [4096, 1024]
    # Suffix embedding (exact algebraic fold of action_in_proj + action_time_mlp_in)
    w_state: torch.Tensor  # [32, 1024]
    b_state: torch.Tensor  # [1024]
    w_fused_in: torch.Tensor  # [32, 1024] = W_in @ W_at1_act
    b_fused_base: torch.Tensor  # [1024] (fp64) = b_in @ W_at1_act + b_at1
    w_at1_time: torch.Tensor  # [1024, 1024] (fp64) = W_at1[1024:, :]
    w_at2: torch.Tensor  # [1024, 1024] = action_time_mlp_out.weight.T
    b_at2: torch.Tensor  # [1024] = action_time_mlp_out.bias
    # Final norm + action_out_proj
    w_out: torch.Tensor  # [1024, 32] (folded with 1 + model.norm.weight)
    b_out: torch.Tensor  # [32]
    # Unfolded raw copies kept for loop_reference verification
    raw_wqkv: List[torch.Tensor]
    raw_wug: List[torch.Tensor]
    raw_norm_in: List[torch.Tensor]
    raw_norm_post: List[torch.Tensor]
    raw_norm_final: torch.Tensor
    raw_w_in: torch.Tensor
    raw_b_in: torch.Tensor
    raw_w_at1: torch.Tensor
    raw_b_at1: torch.Tensor
    raw_w_out: torch.Tensor
    eps: float = 1e-6
    min_period: float = 4e-3
    max_period: float = 4.0

    def b_fused_for_steps(self, num_steps: int) -> List[torch.Tensor]:
        """Compute exact per-step folded bias ``b_fused_in[s]`` [1024] fp32 for ``t_s = 1 - s / num_steps``."""
        ts = euler_times(num_steps)
        out = []
        for s in range(num_steps):
            te = sinusoid(ts[s], dim=WIDTH, min_period=self.min_period, max_period=self.max_period)
            bf = self.b_fused_base + te @ self.w_at1_time
            out.append(bf.float().contiguous())
        return out


def pi0_expert_params(
    expert: Dict[str, torch.Tensor],
    proj: Dict[str, torch.Tensor],
    *,
    eps: float = 1e-6,
    min_period: float = 4e-3,
    max_period: float = 4.0,
) -> PI0ExpertParams:
    """Extract & fold step-invariant pi0 expert weights from categorized checkpoint tensors."""
    f = lambda d, k: d[k].detach().float().clone()
    wqkv, wo, wug, wd = [], [], [], []
    raw_wqkv, raw_wug, raw_norm_in, raw_norm_post = [], [], [], []

    for i in range(N_LAYERS):
        p = f"model.layers.{i}."
        g_in = 1.0 + f(expert, p + "input_layernorm.weight")
        g_post = 1.0 + f(expert, p + "post_attention_layernorm.weight")
        qkv = torch.cat(
            [
                f(expert, p + "self_attn.q_proj.weight").T,
                f(expert, p + "self_attn.k_proj.weight").T,
                f(expert, p + "self_attn.v_proj.weight").T,
            ],
            dim=1,
        ).contiguous()
        ug = torch.cat(
            [f(expert, p + "mlp.up_proj.weight"), f(expert, p + "mlp.gate_proj.weight")],
            dim=0,
        ).T.contiguous()

        raw_wqkv.append(qkv)
        raw_wug.append(ug)
        raw_norm_in.append(f(expert, p + "input_layernorm.weight"))
        raw_norm_post.append(f(expert, p + "post_attention_layernorm.weight"))

        wqkv.append((g_in[:, None] * qkv).contiguous())
        wo.append(f(expert, p + "self_attn.o_proj.weight").T.contiguous())
        wug.append((g_post[:, None] * ug).contiguous())
        wd.append(f(expert, p + "mlp.down_proj.weight").T.contiguous())

    # Exact fp64 algebraic fold of action_in_proj + action_time_mlp_in
    w_in = f(proj, "action_in_proj.weight").T.double()  # [32, 1024]
    b_in = f(proj, "action_in_proj.bias").double()  # [1024]
    w_at1 = f(proj, "action_time_mlp_in.weight").T.double()  # [2048, 1024]
    b_at1 = f(proj, "action_time_mlp_in.bias").double()  # [1024]
    w_at1_act = w_at1[:WIDTH, :]  # [1024, 1024]
    w_at1_time = w_at1[WIDTH:, :].contiguous()  # [1024, 1024]

    w_fused_in = (w_in @ w_at1_act).float().contiguous()
    b_fused_base = (b_in @ w_at1_act + b_at1).contiguous()

    norm_f = f(expert, "model.norm.weight")
    raw_w_out = f(proj, "action_out_proj.weight").T.contiguous()
    w_out = ((1.0 + norm_f)[:, None] * raw_w_out).contiguous()

    return PI0ExpertParams(
        wqkv=wqkv,
        wo=wo,
        wug=wug,
        wd=wd,
        w_state=f(proj, "state_proj.weight").T.contiguous(),
        b_state=f(proj, "state_proj.bias").contiguous(),
        w_fused_in=w_fused_in,
        b_fused_base=b_fused_base,
        w_at1_time=w_at1_time,
        w_at2=f(proj, "action_time_mlp_out.weight").T.contiguous(),
        b_at2=f(proj, "action_time_mlp_out.bias").contiguous(),
        w_out=w_out,
        b_out=f(proj, "action_out_proj.bias").contiguous(),
        raw_wqkv=raw_wqkv,
        raw_wug=raw_wug,
        raw_norm_in=raw_norm_in,
        raw_norm_post=raw_norm_post,
        raw_norm_final=norm_f,
        raw_w_in=w_in.float().contiguous(),
        raw_b_in=b_in.float().contiguous(),
        raw_w_at1=w_at1.float().contiguous(),
        raw_b_at1=b_at1.float().contiguous(),
        raw_w_out=raw_w_out,
        eps=eps,
        min_period=min_period,
        max_period=max_period,
    )


def precompute_rope_cos_sin(head_dim: int = DH, max_seq_len: int = 2048, base: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split-half RoPE cos/sin tables ``[max_seq_len, head_dim]`` matching HF GemmaRotaryEmbedding."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return torch.cos(emb), torch.sin(emb)


def attention_inputs_pi0(
    valid: torch.Tensor,
    *,
    action_horizon: int,
    suffix_rows: int,
    prefix_keys: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    scale: float = 1.0 / 16.0,
) -> Dict[str, torch.Tensor]:
    """Build exact pi0 2D causal-block state/action attention mask and RoPE rows.

    Suffix layout (length ``S = suffix_rows``):
      - Row 0: state token (position ``n_valid``), attends ``[valid prefix, row 0]`` ONLY.
      - Rows ``1..H``: action tokens (positions ``n_valid + 1 .. n_valid + H``), attend ``[valid prefix, row 0, rows 1..H]``.
      - Rows ``H+1..S-1``: tile padding (attend valid prefix + row 0 + rows 1..H so softmax is well-formed; discarded).

    Returns:
      - ``exp_mask``: ``[1, 1, S, prefix_keys + S]`` float32 additive bias (0.0 valid, -30000.0 masked)
      - ``cosq, sinq, cosk, sink``: ``[1, 1, S, 256]`` float32
      - ``n_valid``: ``[1]`` long
    """
    valid = valid.reshape(1, -1).bool()
    b, p = valid.shape
    assert b == 1
    if prefix_keys < p:
        raise ValueError(f"prefix_keys={prefix_keys} < prefix_len={p}")
    h = int(action_horizon)
    s = int(suffix_rows)
    if 1 + h > s:
        raise ValueError(f"1 + action_horizon ({1 + h}) > suffix_rows ({s})")

    pre_key = torch.where(valid, 0.0, MASK_NEG)  # [1, P]
    if prefix_keys > p:
        pre_key = torch.cat([pre_key, torch.full((1, prefix_keys - p), MASK_NEG)], dim=1)

    total_k = prefix_keys + s
    exp_mask = torch.full((1, 1, s, total_k), MASK_NEG, dtype=torch.float32)
    # All suffix query rows see the exact same valid prefix keys
    exp_mask[0, 0, :, :prefix_keys] = pre_key[0][None, :]
    # Row 0 (state query): sees ONLY suffix key 0 (itself); action keys 1..H remain MASK_NEG!
    exp_mask[0, 0, 0, prefix_keys + 0] = 0.0
    # Rows 1..S-1 (action queries + pad queries): see suffix keys 0..H (state + all real actions)
    exp_mask[0, 0, 1:, prefix_keys : prefix_keys + 1 + h] = 0.0

    n_valid = valid.long().sum(dim=1)  # [1]
    rows = n_valid[:, None] + torch.arange(s, dtype=torch.long)[None, :]  # [1, S]
    c = cos[rows]  # [1, S, 256]
    sn = sin[rows]  # [1, S, 256]
    half = c.shape[-1] // 2
    s_signed = torch.cat([-sn[..., :half], sn[..., half:]], dim=-1)

    return {
        "exp_mask": exp_mask.contiguous(),
        "cosq": (c * scale)[:, None].contiguous(),
        "sinq": (s_signed * scale)[:, None].contiguous(),
        "cosk": c[:, None].contiguous(),
        "sink": s_signed[:, None].contiguous(),
        "n_valid": n_valid,
    }


def _rope(x: torch.Tensor, cos: torch.Tensor, sin_signed: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return x * cos + torch.cat([x[..., half:], x[..., :half]], dim=-1) * sin_signed


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def loop_reference(
    p: PI0ExpertParams,
    kv: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    att: Dict[str, torch.Tensor],
    state: torch.Tensor,
    noise: torch.Tensor,
    *,
    num_steps: int = 10,
) -> torch.Tensor:
    """Plain fp32 pi0 denoising loop (unfolded weights, exact LeRobot/OpenPI formulas).

    ``state``: ``[32]``; ``noise``: ``[H, 32]``. Returns clean actions ``[H, 32]``.
    """
    h_len = noise.shape[0]
    s_len = att["cosq"].shape[2]
    mask = att["exp_mask"][0, 0].float()  # [S, P' + S]
    cosq = att["cosq"][0, 0].float()
    sinq = att["sinq"][0, 0].float()
    cosk = att["cosk"][0, 0].float()
    sink = att["sink"][0, 0].float()

    x_t = noise.float().clone()  # [H, 32]
    ts = euler_times(num_steps)
    dt = -1.0 / float(num_steps)
    state_emb = (state.float().reshape(1, 32) @ p.w_state + p.b_state)  # [1, 1024]

    for s in range(num_steps):
        te = sinusoid(ts[s], dim=WIDTH, min_period=p.min_period, max_period=p.max_period).float()
        act_emb = x_t @ p.raw_w_in + p.raw_b_in  # [H, 1024]
        at_in = torch.cat([act_emb, te[None, :].expand(h_len, -1)], dim=-1)  # [H, 2048]
        at_emb = F.silu(at_in @ p.raw_w_at1 + p.raw_b_at1) @ p.w_at2 + p.b_at2  # [H, 1024]
        x = torch.zeros(s_len, WIDTH, dtype=torch.float32)
        x[0] = state_emb[0]
        x[1 : 1 + h_len] = at_emb

        for l in range(N_LAYERS):
            n = x * _rms(x, p.eps) * (1.0 + p.raw_norm_in[l])
            qkv = n @ p.raw_wqkv[l]
            q = qkv[:, : NH * DH].reshape(s_len, NH, DH)
            k = _rope(qkv[:, NH * DH : NH * DH + DH], cosk, sink)
            v = qkv[:, NH * DH + DH :]
            q = torch.stack([_rope(q[:, hi], cosq, sinq) for hi in range(NH)], dim=1)
            kk = torch.cat([kv[l][0].float(), k], dim=0)
            vv = torch.cat([kv[l][1].float(), v], dim=0)
            sc = torch.einsum("shd,kd->hsk", q, kk) + mask[None, :, :]
            pr = torch.softmax(sc, dim=-1)
            ctx = torch.einsum("hsk,kd->shd", pr, vv).reshape(s_len, NH * DH)
            x = x + ctx @ p.wo[l]
            n = x * _rms(x, p.eps) * (1.0 + p.raw_norm_post[l])
            ug = n @ p.raw_wug[l]
            h = ug[:, :MLP] * F.gelu(ug[:, MLP:], approximate="tanh")
            x = x + h @ p.wd[l]

        n = x * _rms(x, p.eps) * (1.0 + p.raw_norm_final)
        v_all = n @ p.raw_w_out + p.b_out
        x_t = x_t + dt * v_all[1 : 1 + h_len]
    return x_t


def loop_decomposed(
    p: PI0ExpertParams,
    kv: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    att: Dict[str, torch.Tensor],
    state: torch.Tensor,
    noise_padded: torch.Tensor,
    *,
    action_horizon: int,
    chunk_tiles: int,
    num_steps: int = 10,
) -> torch.Tensor:
    """Exact kernel decomposition in fp32 (algebraically folded suffix MLP, folded RMSNorm, chunked flash merge)."""
    s_len = noise_padded.shape[0]
    p_len = kv[0][0].shape[0]
    nkt = (p_len + s_len) // TILE
    nch = nkt // chunk_tiles
    mask = att["exp_mask"][0, 0].float()
    cosq = att["cosq"][0, 0].float()
    sinq = att["sinq"][0, 0].float()
    cosk = att["cosk"][0, 0].float()
    sink = att["sink"][0, 0].float()

    b_fused = p.b_fused_for_steps(num_steps)
    dt = -1.0 / float(num_steps)
    x_t = noise_padded.float().clone()  # [S, 32], row 0 = 0, rows 1..H = noise
    state_tile = torch.zeros(TILE, 32, dtype=torch.float32)
    state_tile[0] = state.float().reshape(32)
    m_row0 = torch.zeros(TILE, 1)
    m_row0[0, 0] = 1.0
    m_rows1 = 1.0 - m_row0

    for s in range(num_steps):
        h_at = F.silu(x_t @ p.w_fused_in + b_fused[s])  # [S, 1024]
        x_act = h_at @ p.w_at2 + p.b_at2
        x_st = state_tile @ p.w_state + p.b_state
        x = x_act.clone()
        x[:TILE] = m_row0 * x_st + m_rows1 * x_act[:TILE]

        for l in range(N_LAYERS):
            r_in = _rms(x, p.eps)
            qkv = r_in * (x @ p.wqkv[l])
            q = qkv[:, : NH * DH].reshape(s_len, NH, DH)
            k = _rope(qkv[:, NH * DH : NH * DH + DH], cosk, sink)
            v = qkv[:, NH * DH + DH :]
            q = torch.stack([_rope(q[:, hi], cosq, sinq) for hi in range(NH)], dim=1)
            kk = torch.cat([kv[l][0].float(), k], dim=0)
            vv = torch.cat([kv[l][1].float(), v], dim=0)
            ctx = torch.zeros(s_len, NH, DH)
            for hi in range(NH):
                parts = []
                for kc in range(nch):
                    sl = slice(kc * chunk_tiles * TILE, (kc + 1) * chunk_tiles * TILE)
                    sc = q[:, hi] @ kk[sl].T + mask[:, sl]
                    m = sc.max(dim=-1, keepdim=True).values
                    pr = torch.exp(sc - m)
                    parts.append((m, pr.sum(dim=-1, keepdim=True), pr @ vv[sl]))
                M = torch.stack([pt[0] for pt in parts]).max(dim=0).values
                w = [torch.exp(pt[0] - M) for pt in parts]
                L = sum(wi * pt[1] for wi, pt in zip(w, parts))
                ctx[:, hi] = sum((wi / L) * pt[2] for wi, pt in zip(w, parts))
            x = x + ctx.reshape(s_len, -1) @ p.wo[l]
            r_post = _rms(x, p.eps)
            ug = r_post * (x @ p.wug[l])
            h = ug[:, :MLP] * F.gelu(ug[:, MLP:], approximate="tanh")
            down = torch.zeros(s_len, WIDTH)
            for kg in range(8):
                down = down + h[:, kg * 512 : (kg + 1) * 512] @ p.wd[l][kg * 512 : (kg + 1) * 512]
            x = x + down

        v = _rms(x, p.eps) * (x @ p.w_out) + p.b_out
        x_t = x_t + dt * v
    return x_t[1 : 1 + action_horizon]


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    d = (a.norm() * b.norm()).item()
    return float((a @ b).item() / d) if d > 0 else float("nan")
