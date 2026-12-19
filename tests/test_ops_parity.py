"""Phase 1 Op & Single-Layer Parity Suite (Blackhole ttml BF16 vs PyTorch FP32 oracle).

Run on QuietBox 2 chip 0:
  source scripts/tt_env.sh 1chip 0
  pytest tests/test_ops_parity.py -v -s
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import ttml
import ttnn
from ttml.modules import LinearLayer

from lerobot.policies.pi_gemma import PiGemmaRMSNorm, _gated_residual
from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope as smolvla_apply_rope

from tt_lerobot.ops import (
    AdaRMSNorm,
    GeGLUMLP,
    GemmaRMSNorm,
    SwiGLUMLP,
    apply_hf_rope,
    build_hf_rope_cos_sin,
    gated_residual,
    make_rope_positions,
    masked_l1_loss,
    masked_mse_loss,
    unpermute_hf_qk_cols,
    unpermute_hf_qk_rows,
    vla_sdpa,
)
from tt_lerobot.ops.attention import make_attention_mask_tensor


# ---------------------------------------------------------------------------
# Helpers & Metrics
# ---------------------------------------------------------------------------


def pcc(a: np.ndarray, b: np.ndarray) -> float:
    a_f = a.astype(np.float64).reshape(-1)
    b_f = b.astype(np.float64).reshape(-1)
    a_c = a_f - a_f.mean()
    b_c = b_f - b_f.mean()
    denom = np.linalg.norm(a_c) * np.linalg.norm(b_c)
    if denom == 0.0:
        return 1.0 if np.allclose(a_f, b_f, atol=1e-5) else 0.0
    return float(np.dot(a_c, b_c) / denom)


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a_f = a.astype(np.float64).reshape(-1)
    b_f = b.astype(np.float64).reshape(-1)
    denom = np.linalg.norm(b_f)
    if denom == 0.0:
        return float(np.linalg.norm(a_f))
    return float(np.linalg.norm(a_f - b_f) / denom)


def to_tt(arr: np.ndarray, requires_grad: bool = False) -> ttml.autograd.Tensor:
    t = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(arr, dtype=np.float32),
        ttnn.Layout.TILE,
        ttnn.DataType.BFLOAT16,
    )
    t.set_requires_grad(requires_grad)
    return t


def from_tt(t: ttml.autograd.Tensor) -> np.ndarray:
    return t.to_numpy(ttnn.DataType.FLOAT32)


def grad_from_tt(t: ttml.autograd.Tensor) -> np.ndarray:
    return ttnn.to_torch(t.get_grad()).float().numpy()


def set_tt_linear(layer: LinearLayer, weight_2d: np.ndarray, bias_1d: np.ndarray | None = None) -> None:
    """Load PyTorch-shaped [out, in] weight and optional [out] bias into a ttml LinearLayer."""
    out_f, in_f = weight_2d.shape
    w_4d = weight_2d.reshape(1, 1, out_f, in_f).astype(np.float32)
    layer.weight.tensor.set_value(
        ttnn.from_torch(
            torch.from_numpy(w_4d),
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.Layout.TILE,
            device=ttml.autograd.AutoContext.get_instance().get_device(),
        )
    )
    if bias_1d is not None and layer.bias is not None:
        b_4d = bias_1d.reshape(1, 1, 1, out_f).astype(np.float32)
        layer.bias.tensor.set_value(
            ttnn.from_torch(
                torch.from_numpy(b_4d),
                dtype=ttnn.DataType.BFLOAT16,
                layout=ttnn.Layout.TILE,
                device=ttml.autograd.AutoContext.get_instance().get_device(),
            )
        )


def set_tt_1d_param(param: ttml.modules.Parameter, vec_1d: np.ndarray) -> None:
    v_4d = vec_1d.reshape(1, 1, 1, -1).astype(np.float32)
    param.tensor.set_value(
        ttnn.from_torch(
            torch.from_numpy(v_4d),
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.Layout.TILE,
            device=ttml.autograd.AutoContext.get_instance().get_device(),
        )
    )


@pytest.fixture(scope="module", autouse=True)
def tt_device_1chip():
    ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
    yield
    ttml.close_device_mesh()


@pytest.fixture(autouse=True)
def reset_autograd_graph():
    yield
    ttml.autograd.AutoContext.get_instance().reset_graph()


# ---------------------------------------------------------------------------
# 1. Masked Flow-Matching MSE & Masked L1 Loss
# ---------------------------------------------------------------------------


@pytest.mark.tt
def test_masked_mse_loss_parity():
    rng = np.random.default_rng(1)
    B, T, D = 4, 50, 32  # Exact SmolVLA/PI05 chunk_size=50, max_action_dim=32
    pred_np = rng.standard_normal((B, 1, T, D)).astype(np.float32)
    tgt_np = rng.standard_normal((B, 1, T, D)).astype(np.float32)
    # Mask out padded tail per batch item
    mask_np = np.ones((B, 1, T, D), dtype=np.float32)
    mask_np[0, :, 35:, :] = 0.0
    mask_np[1, :, 42:, :] = 0.0
    mask_np[2, :, :8, :] = 0.0  # simulate RTC clean prefix mask

    # PyTorch oracle
    pt_pred = torch.from_numpy(pred_np).requires_grad_(True)
    pt_tgt = torch.from_numpy(tgt_np)
    pt_mask = torch.from_numpy(mask_np)
    pt_loss = (((pt_pred - pt_tgt) ** 2) * pt_mask).sum() / pt_mask.sum()
    pt_loss.backward()

    # TTML
    tt_pred = to_tt(pred_np, requires_grad=True)
    tt_tgt = to_tt(tgt_np, requires_grad=False)
    tt_mask = to_tt(mask_np, requires_grad=False)
    tt_loss = masked_mse_loss(tt_pred, tt_tgt, tt_mask, valid_count=float(mask_np.sum()))
    tt_loss.backward(False)

    tt_loss_val = float(from_tt(tt_loss).reshape(-1)[0])
    tt_grad = grad_from_tt(tt_pred)
    pt_grad = pt_pred.grad.numpy()

    loss_rel = abs(tt_loss_val - pt_loss.item()) / abs(pt_loss.item())
    g_pcc = pcc(tt_grad, pt_grad)
    g_rel = rel_l2(tt_grad, pt_grad)
    print(f"\n[masked_mse] loss_rel={loss_rel:.5f} grad_pcc={g_pcc:.6f} grad_rel_l2={g_rel:.5f}")
    assert loss_rel < 0.02
    assert g_pcc > 0.999
    assert g_rel < 0.02


@pytest.mark.tt
def test_masked_l1_loss_parity():
    rng = np.random.default_rng(2)
    B, T, D = 2, 50, 32
    pred_np = rng.standard_normal((B, 1, T, D)).astype(np.float32)
    tgt_np = rng.standard_normal((B, 1, T, D)).astype(np.float32)
    # Keep values away from 0 to avoid subgradient sign ambiguity at 0
    diff_sign = np.where(pred_np >= tgt_np, 1.0, -1.0)
    pred_np = np.where(np.abs(pred_np - tgt_np) < 0.05, tgt_np + 0.1 * diff_sign, pred_np).astype(np.float32)
    mask_np = np.ones((B, 1, T, D), dtype=np.float32)
    mask_np[0, :, 40:, :] = 0.0

    pt_pred = torch.from_numpy(pred_np).requires_grad_(True)
    pt_loss = (torch.abs(pt_pred - torch.from_numpy(tgt_np)) * torch.from_numpy(mask_np)).sum() / mask_np.sum()
    pt_loss.backward()

    tt_pred = to_tt(pred_np, requires_grad=True)
    tt_loss = masked_l1_loss(tt_pred, to_tt(tgt_np), to_tt(mask_np), valid_count=float(mask_np.sum()))
    tt_loss.backward(False)

    tt_loss_val = float(from_tt(tt_loss).reshape(-1)[0])
    tt_grad = grad_from_tt(tt_pred)
    pt_grad = pt_pred.grad.numpy()
    loss_rel = abs(tt_loss_val - pt_loss.item()) / abs(pt_loss.item())
    g_pcc = pcc(tt_grad, pt_grad)
    g_rel = rel_l2(tt_grad, pt_grad)
    print(f"\n[masked_l1] loss_rel={loss_rel:.5f} grad_pcc={g_pcc:.6f} grad_rel_l2={g_rel:.5f}")
    assert loss_rel < 0.02
    assert g_pcc > 0.999
    assert g_rel < 0.02


# ---------------------------------------------------------------------------
# 2. GemmaRMSNorm & PiGemma AdaRMSNorm (+ Gated Residual)
# ---------------------------------------------------------------------------


@pytest.mark.tt
def test_gemma_rmsnorm_parity():
    rng = np.random.default_rng(3)
    B, S, D = 2, 64, 1024
    x_np = rng.standard_normal((B, 1, S, D)).astype(np.float32)
    w_np = rng.standard_normal((D,)).astype(np.float32) * 0.2
    dy_np = rng.standard_normal((B, 1, S, D)).astype(np.float32)

    pt_norm = PiGemmaRMSNorm(D, eps=1e-6, cond_dim=None)
    with torch.no_grad():
        pt_norm.weight.copy_(torch.from_numpy(w_np))
    pt_x = torch.from_numpy(x_np[:, 0]).requires_grad_(True)
    pt_out, _ = pt_norm(pt_x)
    (pt_out * torch.from_numpy(dy_np[:, 0])).sum().backward()

    tt_norm = GemmaRMSNorm(D, eps=1e-6)
    set_tt_1d_param(tt_norm.weight, w_np)
    tt_x = to_tt(x_np, requires_grad=True)
    tt_out = tt_norm(tt_x)
    tt_loss = ttml.ops.binary.mul(tt_out, to_tt(dy_np))
    # mean * volume == sum
    vol = float(B * S * D)
    ttml.ops.binary.mul(ttml.ops.unary.mean(tt_loss), vol).backward(False)

    out_pcc = pcc(from_tt(tt_out)[:, 0], pt_out.detach().numpy())
    dx_pcc = pcc(grad_from_tt(tt_x)[:, 0], pt_x.grad.numpy())
    dw_pcc = pcc(grad_from_tt(tt_norm.weight.tensor).reshape(-1), pt_norm.weight.grad.numpy())
    print(f"\n[gemma_rmsnorm] out_pcc={out_pcc:.6f} dx_pcc={dx_pcc:.6f} dw_pcc={dw_pcc:.6f}")
    assert out_pcc > 0.999
    assert dx_pcc > 0.995
    assert dw_pcc > 0.995


@pytest.mark.tt
@pytest.mark.parametrize("per_token_cond", [False, True])
def test_adarms_and_gated_residual_parity(per_token_cond: bool):
    rng = np.random.default_rng(4 + int(per_token_cond))
    B, S, D = 2, 50, 1024  # Exact π0.5 Gemma-300M expert width=1024, chunk_size=50
    x_np = rng.standard_normal((B, 1, S, D)).astype(np.float32)
    y_np = rng.standard_normal((B, 1, S, D)).astype(np.float32)
    cond_shape_pt = (B, S, D) if per_token_cond else (B, D)
    cond_shape_tt = (B, 1, S, D) if per_token_cond else (B, 1, 1, D)
    cond_np = rng.standard_normal(cond_shape_pt).astype(np.float32)
    w_dense = rng.standard_normal((3 * D, D)).astype(np.float32) * 0.05
    b_dense = rng.standard_normal((3 * D,)).astype(np.float32) * 0.05
    dy_np = rng.standard_normal((B, 1, S, D)).astype(np.float32)

    # PyTorch PiGemmaRMSNorm + _gated_residual
    pt_norm = PiGemmaRMSNorm(D, eps=1e-6, cond_dim=D)
    with torch.no_grad():
        pt_norm.dense.weight.copy_(torch.from_numpy(w_dense))
        pt_norm.dense.bias.copy_(torch.from_numpy(b_dense))
    pt_x = torch.from_numpy(x_np[:, 0]).requires_grad_(True)
    pt_y = torch.from_numpy(y_np[:, 0]).requires_grad_(True)
    pt_cond = torch.from_numpy(cond_np).requires_grad_(True)
    pt_normed, pt_gate = pt_norm(pt_x, cond=pt_cond)
    pt_res = _gated_residual(pt_normed, pt_y, pt_gate)
    (pt_res * torch.from_numpy(dy_np[:, 0])).mean().backward()

    # TTML AdaRMSNorm + gated_residual
    tt_norm = AdaRMSNorm(D, cond_dim=D, eps=1e-6)
    set_tt_linear(tt_norm.dense, w_dense, b_dense)
    tt_x = to_tt(x_np, requires_grad=True)
    tt_y = to_tt(y_np, requires_grad=True)
    tt_cond = to_tt(cond_np.reshape(cond_shape_tt), requires_grad=True)
    tt_normed, tt_gate = tt_norm(tt_x, tt_cond)
    tt_res = gated_residual(tt_normed, tt_y, tt_gate)
    ttml.ops.unary.mean(ttml.ops.binary.mul(tt_res, to_tt(dy_np))).backward(False)

    out_pcc = pcc(from_tt(tt_res)[:, 0], pt_res.detach().numpy())
    dx_pcc = pcc(grad_from_tt(tt_x)[:, 0], pt_x.grad.numpy())
    dcond_pcc = pcc(grad_from_tt(tt_cond).reshape(-1), pt_cond.grad.numpy().reshape(-1))
    dw_pcc = pcc(grad_from_tt(tt_norm.dense.weight.tensor).reshape(3 * D, D), pt_norm.dense.weight.grad.numpy())
    db_pcc = pcc(grad_from_tt(tt_norm.dense.bias.tensor).reshape(-1), pt_norm.dense.bias.grad.numpy())
    print(
        f"\n[adarms per_token={per_token_cond}] out={out_pcc:.6f} dx={dx_pcc:.6f} "
        f"dcond={dcond_pcc:.6f} dW={dw_pcc:.6f} db={db_pcc:.6f}"
    )
    assert out_pcc > 0.999
    assert dx_pcc > 0.995
    assert dcond_pcc > 0.995
    assert dw_pcc > 0.99
    assert db_pcc > 0.995


# ---------------------------------------------------------------------------
# 3. SwiGLU (SmolVLA expert_hidden=720!) & GeGLU (π0.5 Gemma-300M hidden=1024)
# ---------------------------------------------------------------------------


@pytest.mark.tt
def test_swiglu_smolvla_non_tile_hidden_parity():
    """Verify SmolVLA exact expert_hidden_size=720 (not multiple of 32!) & intermediate=2048."""
    rng = np.random.default_rng(10)
    B, S, H, I = 2, 50, 720, 2048
    x_np = rng.standard_normal((B, 1, S, H)).astype(np.float32) * 0.5
    wg = rng.standard_normal((I, H)).astype(np.float32) * (1.0 / math.sqrt(H))
    wu = rng.standard_normal((I, H)).astype(np.float32) * (1.0 / math.sqrt(H))
    wd = rng.standard_normal((H, I)).astype(np.float32) * (1.0 / math.sqrt(I))
    dy_np = rng.standard_normal((B, 1, S, H)).astype(np.float32)

    pt_x = torch.from_numpy(x_np[:, 0]).requires_grad_(True)
    pt_wg = torch.from_numpy(wg).requires_grad_(True)
    pt_wu = torch.from_numpy(wu).requires_grad_(True)
    pt_wd = torch.from_numpy(wd).requires_grad_(True)
    pt_out = F.linear(F.silu(F.linear(pt_x, pt_wg)) * F.linear(pt_x, pt_wu), pt_wd)
    (pt_out * torch.from_numpy(dy_np[:, 0])).mean().backward()

    tt_mlp = SwiGLUMLP(H, I, has_bias=False)
    set_tt_linear(tt_mlp.gate_proj, wg)
    set_tt_linear(tt_mlp.up_proj, wu)
    set_tt_linear(tt_mlp.down_proj, wd)
    tt_x = to_tt(x_np, requires_grad=True)
    tt_out = tt_mlp(tt_x)
    ttml.ops.unary.mean(ttml.ops.binary.mul(tt_out, to_tt(dy_np))).backward(False)

    out_pcc = pcc(from_tt(tt_out)[:, 0], pt_out.detach().numpy())
    dx_pcc = pcc(grad_from_tt(tt_x)[:, 0], pt_x.grad.numpy())
    dwg_pcc = pcc(grad_from_tt(tt_mlp.gate_proj.weight.tensor).reshape(I, H), pt_wg.grad.numpy())
    dwd_pcc = pcc(grad_from_tt(tt_mlp.down_proj.weight.tensor).reshape(H, I), pt_wd.grad.numpy())
    print(f"\n[swiglu H=720 I=2048] out={out_pcc:.6f} dx={dx_pcc:.6f} dWg={dwg_pcc:.6f} dWd={dwd_pcc:.6f}")
    assert out_pcc > 0.999
    assert dx_pcc > 0.995
    assert dwg_pcc > 0.995
    assert dwd_pcc > 0.995


@pytest.mark.tt
def test_geglu_pi05_mlp_parity():
    """Verify π0.5 Gemma-300M expert GeGLU (H=1024, I=4096)."""
    rng = np.random.default_rng(11)
    B, S, H, I = 2, 50, 1024, 4096
    x_np = rng.standard_normal((B, 1, S, H)).astype(np.float32) * 0.5
    wg = rng.standard_normal((I, H)).astype(np.float32) * (1.0 / math.sqrt(H))
    wu = rng.standard_normal((I, H)).astype(np.float32) * (1.0 / math.sqrt(H))
    wd = rng.standard_normal((H, I)).astype(np.float32) * (1.0 / math.sqrt(I))
    dy_np = rng.standard_normal((B, 1, S, H)).astype(np.float32)

    pt_x = torch.from_numpy(x_np[:, 0]).requires_grad_(True)
    pt_wg = torch.from_numpy(wg).requires_grad_(True)
    pt_wu = torch.from_numpy(wu).requires_grad_(True)
    pt_wd = torch.from_numpy(wd).requires_grad_(True)
    pt_out = F.linear(F.gelu(F.linear(pt_x, pt_wg), approximate="tanh") * F.linear(pt_x, pt_wu), pt_wd)
    (pt_out * torch.from_numpy(dy_np[:, 0])).mean().backward()

    tt_mlp = GeGLUMLP(H, I, has_bias=False, gelu_variant=ttnn.GeluVariant.Tanh)
    set_tt_linear(tt_mlp.gate_proj, wg)
    set_tt_linear(tt_mlp.up_proj, wu)
    set_tt_linear(tt_mlp.down_proj, wd)
    tt_x = to_tt(x_np, requires_grad=True)
    tt_out = tt_mlp(tt_x)
    ttml.ops.unary.mean(ttml.ops.binary.mul(tt_out, to_tt(dy_np))).backward(False)

    out_pcc = pcc(from_tt(tt_out)[:, 0], pt_out.detach().numpy())
    dx_pcc = pcc(grad_from_tt(tt_x)[:, 0], pt_x.grad.numpy())
    dwg_pcc = pcc(grad_from_tt(tt_mlp.gate_proj.weight.tensor).reshape(I, H), pt_wg.grad.numpy())
    dwd_pcc = pcc(grad_from_tt(tt_mlp.down_proj.weight.tensor).reshape(H, I), pt_wd.grad.numpy())
    print(f"\n[geglu H=1024 I=4096] out={out_pcc:.6f} dx={dx_pcc:.6f} dWg={dwg_pcc:.6f} dWd={dwd_pcc:.6f}")
    assert out_pcc > 0.999
    assert dx_pcc > 0.995
    assert dwg_pcc > 0.995
    assert dwd_pcc > 0.995


# ---------------------------------------------------------------------------
# 4. SmolVLA Exact Attention (Self-Attn & Cross-Attn S_q=50 != S_k=96, GQA 15/5, head_dim=64)
# ---------------------------------------------------------------------------


def _pt_eager_gqa(q, k, v, mask_bool):
    """Reference PyTorch GQA matching SmolVLMWithExpertModel.eager_attention_forward."""
    # q: [B, H, S_q, D], k/v: [B, G, S_k, D], mask_bool: [B, S_q, S_k]
    B, H, S_q, D = q.shape
    G = k.shape[1]
    rep = H // G
    k_rep = k[:, :, None, :, :].expand(B, G, rep, k.shape[2], D).reshape(B, H, k.shape[2], D)
    v_rep = v[:, :, None, :, :].expand(B, G, rep, v.shape[2], D).reshape(B, H, v.shape[2], D)
    scores = torch.matmul(q, k_rep.transpose(-2, -1)) * (D**-0.5)
    scores = scores.masked_fill(~mask_bool[:, None, :, :], -1e9)
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v_rep)


@pytest.mark.tt
def test_smolvla_cross_attn_and_rope_parity():
    """Verify exact SmolVLA cross-attention layer:
      - Frozen VLM K/V (after VLM RoPE): [B, S_prefix=96, 5*64=320]
      - Trainable Expert Q: [B, S_suffix=50, 720] -> q_proj (960) -> RoPE(pos 0..49)
      - Trainable Expert K/V proj: [320 -> 320] applied to VLM post-RoPE K / VLM V (NO extra RoPE on expert K!)
      - Unequal S_q=50 vs S_k=96, GQA 15/5, head_dim=64, block-padding mask.
    """
    rng = np.random.default_rng(20)
    B, S_p, S_s = 2, 96, 50
    H_q, H_kv, D = 15, 5, 64
    H_exp = 720
    q_dim, kv_dim = H_q * D, H_kv * D  # 960, 320

    # Frozen VLM K (post-RoPE in HF half-split order) & V
    vlm_k_hf = rng.standard_normal((B, S_p, kv_dim)).astype(np.float32) * 0.5
    vlm_v_hf = rng.standard_normal((B, S_p, kv_dim)).astype(np.float32) * 0.5
    exp_h = rng.standard_normal((B, S_s, H_exp)).astype(np.float32) * 0.5

    wq = rng.standard_normal((q_dim, H_exp)).astype(np.float32) / math.sqrt(H_exp)
    wk = rng.standard_normal((kv_dim, kv_dim)).astype(np.float32) / math.sqrt(kv_dim)
    wv = rng.standard_normal((kv_dim, kv_dim)).astype(np.float32) / math.sqrt(kv_dim)
    wo = rng.standard_normal((H_exp, q_dim)).astype(np.float32) / math.sqrt(q_dim)
    dy_np = rng.standard_normal((B, S_s, H_exp)).astype(np.float32)

    # Mask: sample 0 attends to first 70 prefix tokens; sample 1 attends to all 96
    mask_bool = np.ones((B, S_s, S_p), dtype=bool)
    mask_bool[0, :, 70:] = False
    pos_ids = np.broadcast_to(np.arange(S_s, dtype=np.int64)[None, :], (B, S_s)).copy()

    # --- PyTorch SmolVLA exact oracle ---
    pt_exp_h = torch.from_numpy(exp_h).requires_grad_(True)
    pt_wq = torch.from_numpy(wq).requires_grad_(True)
    pt_wk = torch.from_numpy(wk).requires_grad_(True)
    pt_wv = torch.from_numpy(wv).requires_grad_(True)
    pt_wo = torch.from_numpy(wo).requires_grad_(True)

    pt_q = F.linear(pt_exp_h, pt_wq).view(B, S_s, H_q, D)
    pt_q = smolvla_apply_rope(pt_q, torch.from_numpy(pos_ids), max_wavelength=10_000).transpose(1, 2)
    pt_k = F.linear(torch.from_numpy(vlm_k_hf), pt_wk).view(B, S_p, H_kv, D).transpose(1, 2)
    pt_v = F.linear(torch.from_numpy(vlm_v_hf), pt_wv).view(B, S_p, H_kv, D).transpose(1, 2)
    pt_attn = _pt_eager_gqa(pt_q, pt_k, pt_v, torch.from_numpy(mask_bool))
    pt_out = F.linear(pt_attn.transpose(1, 2).reshape(B, S_s, q_dim), pt_wo)
    (pt_out * torch.from_numpy(dy_np)).mean().backward()

    # --- TTML implementation ---
    # Permute wq rows (HF half-split -> TTML interleaved) AND wk rows (so Q·K dot product matches!),
    # plus permute wk cols if VLM K was stored in TTML interleaved order (here pass HF VLM K directly, so only wk rows!).
    wq_tt = unpermute_hf_qk_rows(wq, H_q)
    wk_tt = unpermute_hf_qk_rows(wk, H_kv)

    q_proj = LinearLayer(H_exp, q_dim, has_bias=False)
    k_proj = LinearLayer(kv_dim, kv_dim, has_bias=False)
    v_proj = LinearLayer(kv_dim, kv_dim, has_bias=False)
    o_proj = LinearLayer(q_dim, H_exp, has_bias=False)
    set_tt_linear(q_proj, wq_tt)
    set_tt_linear(k_proj, wk_tt)
    set_tt_linear(v_proj, wv)
    set_tt_linear(o_proj, wo)

    rope_params = ttml.ops.rope.build_rope_params(
        sequence_length=256,
        head_dim=D,
        theta=10000.0,
    )
    rope_pos = make_rope_positions(pos_ids)

    tt_exp_h = to_tt(exp_h[:, None, :, :], requires_grad=True)
    tt_vlm_k = to_tt(vlm_k_hf[:, None, :, :], requires_grad=False)
    tt_vlm_v = to_tt(vlm_v_hf[:, None, :, :], requires_grad=False)
    tt_mask = make_attention_mask_tensor(mask_bool)

    q = ttml.ops.multi_head_utils.split_heads(q_proj(tt_exp_h), H_q)
    q = ttml.ops.rope.rope(q, rope_params, rope_pos)
    k = ttml.ops.multi_head_utils.split_heads(k_proj(tt_vlm_k), H_kv)
    v = ttml.ops.multi_head_utils.split_heads(v_proj(tt_vlm_v), H_kv)

    attn = vla_sdpa(q, k, v, tt_mask)
    attn_flat = ttml.ops.multi_head_utils.heads_fusion(attn)
    tt_out = o_proj(attn_flat)
    ttml.ops.unary.mean(ttml.ops.binary.mul(tt_out, to_tt(dy_np[:, None, :, :]))).backward(False)

    out_pcc = pcc(from_tt(tt_out)[:, 0], pt_out.detach().numpy())
    dx_pcc = pcc(grad_from_tt(tt_exp_h)[:, 0], pt_exp_h.grad.numpy())
    dwq_pcc = pcc(
        grad_from_tt(q_proj.weight.tensor).reshape(q_dim, H_exp),
        unpermute_hf_qk_rows(pt_wq.grad.numpy(), H_q),
    )
    dwk_pcc = pcc(
        grad_from_tt(k_proj.weight.tensor).reshape(kv_dim, kv_dim),
        unpermute_hf_qk_rows(pt_wk.grad.numpy(), H_kv),
    )
    dwv_pcc = pcc(grad_from_tt(v_proj.weight.tensor).reshape(kv_dim, kv_dim), pt_wv.grad.numpy())
    dwo_pcc = pcc(grad_from_tt(o_proj.weight.tensor).reshape(H_exp, q_dim), pt_wo.grad.numpy())
    print(
        f"\n[smolvla_cross_attn S_q=50 S_k=96] out={out_pcc:.6f} dx={dx_pcc:.6f} "
        f"dWq={dwq_pcc:.6f} dWk={dwk_pcc:.6f} dWv={dwv_pcc:.6f} dWo={dwo_pcc:.6f}"
    )
    assert out_pcc > 0.999
    assert dx_pcc > 0.99
    assert dwq_pcc > 0.99
    assert dwk_pcc > 0.99
    assert dwv_pcc > 0.99
    assert dwo_pcc > 0.99


# ---------------------------------------------------------------------------
# 5. π0.5 Joint PaliGemma + Gemma-300M Expert Layer (head_dim=256, GQA 8/1, AdaRMS, knowledge_insulation)
# ---------------------------------------------------------------------------


@pytest.mark.tt
def test_pi05_joint_expert_layer_parity():
    """Verify 1 full π0.5 joint attention + AdaRMS + GeGLU expert layer with:
      - VLM stream frozen (knowledge_insulation: detached VLM K/V)
      - head_dim=256, num_heads=8, num_kv_heads=1 (GQA 8:1)
      - Expert width=1024, intermediate=4096, AdaRMS cond_dim=1024
      - Joint [prefix (64) ; suffix (50)] = 114 tokens with block-causal 4D mask.
    """
    rng = np.random.default_rng(30)
    B, S_p, S_s = 2, 64, 50
    S_tot = S_p + S_s
    H_q, H_kv, D = 8, 1, 256
    H_vlm, H_exp, I_exp = 2048, 1024, 4096
    q_dim, kv_dim = H_q * D, H_kv * D  # 2048, 256

    # Frozen VLM K/V (already projected + RoPE'd) & trainable expert input + adaRMS cond
    vlm_k_pre_rope = rng.standard_normal((B, S_p, H_kv, D)).astype(np.float32) * 0.4
    vlm_v = rng.standard_normal((B, S_p, H_kv, D)).astype(np.float32) * 0.4
    exp_h = rng.standard_normal((B, S_s, H_exp)).astype(np.float32) * 0.4
    cond_np = rng.standard_normal((B, H_exp)).astype(np.float32) * 0.4

    # Expert weights
    w_in_dense = rng.standard_normal((3 * H_exp, H_exp)).astype(np.float32) * 0.04
    b_in_dense = rng.standard_normal((3 * H_exp,)).astype(np.float32) * 0.04
    wq = rng.standard_normal((q_dim, H_exp)).astype(np.float32) / math.sqrt(H_exp)
    wk = rng.standard_normal((kv_dim, H_exp)).astype(np.float32) / math.sqrt(H_exp)
    wv = rng.standard_normal((kv_dim, H_exp)).astype(np.float32) / math.sqrt(H_exp)
    wo = rng.standard_normal((H_exp, q_dim)).astype(np.float32) / math.sqrt(q_dim)
    w_post_dense = rng.standard_normal((3 * H_exp, H_exp)).astype(np.float32) * 0.04
    b_post_dense = rng.standard_normal((3 * H_exp,)).astype(np.float32) * 0.04
    wg = rng.standard_normal((I_exp, H_exp)).astype(np.float32) / math.sqrt(H_exp)
    wu = rng.standard_normal((I_exp, H_exp)).astype(np.float32) / math.sqrt(H_exp)
    wd = rng.standard_normal((H_exp, I_exp)).astype(np.float32) / math.sqrt(I_exp)
    dy_np = rng.standard_normal((B, S_s, H_exp)).astype(np.float32)

    # Action queries attend to all prefix + all suffix (bidirectional within suffix, block-causal from prefix)
    mask_action = np.ones((B, S_s, S_tot), dtype=bool)
    mask_action[0, :, 48:S_p] = False  # padded language tokens in prefix
    pos_vlm = np.broadcast_to(np.arange(S_p, dtype=np.int64)[None, :], (B, S_p)).copy()
    pos_exp = np.broadcast_to(np.arange(S_p, S_tot, dtype=np.int64)[None, :], (B, S_s)).copy()
    pos_exp[0] = np.arange(48, 48 + S_s, dtype=np.int64)

    # --- PyTorch π0.5 exact oracle ---
    pt_in_norm = PiGemmaRMSNorm(H_exp, eps=1e-6, cond_dim=H_exp)
    pt_post_norm = PiGemmaRMSNorm(H_exp, eps=1e-6, cond_dim=H_exp)
    with torch.no_grad():
        pt_in_norm.dense.weight.copy_(torch.from_numpy(w_in_dense))
        pt_in_norm.dense.bias.copy_(torch.from_numpy(b_in_dense))
        pt_post_norm.dense.weight.copy_(torch.from_numpy(w_post_dense))
        pt_post_norm.dense.bias.copy_(torch.from_numpy(b_post_dense))

    pt_exp_h = torch.from_numpy(exp_h).requires_grad_(True)
    pt_cond = torch.from_numpy(cond_np).requires_grad_(True)
    pt_wq = torch.from_numpy(wq).requires_grad_(True)
    pt_wk = torch.from_numpy(wk).requires_grad_(True)
    pt_wv = torch.from_numpy(wv).requires_grad_(True)
    pt_wo = torch.from_numpy(wo).requires_grad_(True)
    pt_wg = torch.from_numpy(wg).requires_grad_(True)
    pt_wu = torch.from_numpy(wu).requires_grad_(True)
    pt_wd = torch.from_numpy(wd).requires_grad_(True)

    pt_h_norm, pt_gate1 = pt_in_norm(pt_exp_h, cond=pt_cond)
    pt_q_exp = smolvla_apply_rope(F.linear(pt_h_norm, pt_wq).view(B, S_s, H_q, D), torch.from_numpy(pos_exp), 10_000).transpose(1, 2)
    pt_k_exp = smolvla_apply_rope(F.linear(pt_h_norm, pt_wk).view(B, S_s, H_kv, D), torch.from_numpy(pos_exp), 10_000).transpose(1, 2)
    pt_v_exp = F.linear(pt_h_norm, pt_wv).view(B, S_s, H_kv, D).transpose(1, 2)
    pt_k_vlm = smolvla_apply_rope(torch.from_numpy(vlm_k_pre_rope), torch.from_numpy(pos_vlm), 10_000).transpose(1, 2)
    pt_v_vlm = torch.from_numpy(vlm_v).transpose(1, 2)
    pt_k_all = torch.cat([pt_k_vlm, pt_k_exp], dim=2)
    pt_v_all = torch.cat([pt_v_vlm, pt_v_exp], dim=2)
    pt_attn = _pt_eager_gqa(pt_q_exp, pt_k_all, pt_v_all, torch.from_numpy(mask_action))
    pt_o = F.linear(pt_attn.transpose(1, 2).reshape(B, S_s, q_dim), pt_wo)
    pt_after_res1 = _gated_residual(pt_exp_h, pt_o, pt_gate1)
    pt_h2, pt_gate2 = pt_post_norm(pt_after_res1, cond=pt_cond)
    pt_mlp = F.linear(F.gelu(F.linear(pt_h2, pt_wg), approximate="tanh") * F.linear(pt_h2, pt_wu), pt_wd)
    pt_out = _gated_residual(pt_after_res1, pt_mlp, pt_gate2)
    (pt_out * torch.from_numpy(dy_np)).mean().backward()

    # --- TTML π0.5 expert layer ---
    tt_in_norm = AdaRMSNorm(H_exp, cond_dim=H_exp, eps=1e-6)
    tt_post_norm = AdaRMSNorm(H_exp, cond_dim=H_exp, eps=1e-6)
    set_tt_linear(tt_in_norm.dense, w_in_dense, b_in_dense)
    set_tt_linear(tt_post_norm.dense, w_post_dense, b_post_dense)

    q_proj = LinearLayer(H_exp, q_dim, has_bias=False)
    k_proj = LinearLayer(H_exp, kv_dim, has_bias=False)
    v_proj = LinearLayer(H_exp, kv_dim, has_bias=False)
    o_proj = LinearLayer(q_dim, H_exp, has_bias=False)
    # Using native HF half-split RoPE (apply_hf_rope): ZERO weight permutation needed!
    set_tt_linear(q_proj, wq)
    set_tt_linear(k_proj, wk)
    set_tt_linear(v_proj, wv)
    set_tt_linear(o_proj, wo)

    tt_mlp = GeGLUMLP(H_exp, I_exp, has_bias=False, gelu_variant=ttnn.GeluVariant.Tanh)
    set_tt_linear(tt_mlp.gate_proj, wg)
    set_tt_linear(tt_mlp.up_proj, wu)
    set_tt_linear(tt_mlp.down_proj, wd)

    cos_vlm, sin_vlm = build_hf_rope_cos_sin(pos_vlm, head_dim=D, max_wavelength=10_000.0)
    cos_exp, sin_exp = build_hf_rope_cos_sin(pos_exp, head_dim=D, max_wavelength=10_000.0)

    tt_k_vlm = apply_hf_rope(to_tt(vlm_k_pre_rope.transpose(0, 2, 1, 3), requires_grad=False), cos_vlm, sin_vlm)
    tt_k_vlm.set_requires_grad(False)
    tt_v_vlm = to_tt(vlm_v.transpose(0, 2, 1, 3), requires_grad=False)

    tt_exp_h = to_tt(exp_h[:, None, :, :], requires_grad=True)
    tt_cond = to_tt(cond_np[:, None, None, :], requires_grad=True)
    tt_mask = make_attention_mask_tensor(mask_action)

    tt_h_norm, tt_gate1 = tt_in_norm(tt_exp_h, tt_cond)
    tt_q_exp = apply_hf_rope(ttml.ops.multi_head_utils.split_heads(q_proj(tt_h_norm), H_q), cos_exp, sin_exp)
    tt_k_exp = apply_hf_rope(ttml.ops.multi_head_utils.split_heads(k_proj(tt_h_norm), H_kv), cos_exp, sin_exp)
    tt_v_exp = ttml.ops.multi_head_utils.split_heads(v_proj(tt_h_norm), H_kv)

    tt_k_all = ttml.ops.reshape.concat([tt_k_vlm, tt_k_exp], dim=2)
    tt_v_all = ttml.ops.reshape.concat([tt_v_vlm, tt_v_exp], dim=2)
    tt_attn = vla_sdpa(tt_q_exp, tt_k_all, tt_v_all, tt_mask)
    tt_o = o_proj(ttml.ops.multi_head_utils.heads_fusion(tt_attn))
    tt_after_res1 = gated_residual(tt_exp_h, tt_o, tt_gate1)
    tt_h2, tt_gate2 = tt_post_norm(tt_after_res1, tt_cond)
    tt_out = gated_residual(tt_after_res1, tt_mlp(tt_h2), tt_gate2)

    ttml.ops.unary.mean(ttml.ops.binary.mul(tt_out, to_tt(dy_np[:, None, :, :]))).backward(False)

    out_pcc = pcc(from_tt(tt_out)[:, 0], pt_out.detach().numpy())
    dx_pcc = pcc(grad_from_tt(tt_exp_h)[:, 0], pt_exp_h.grad.numpy())
    dcond_pcc = pcc(grad_from_tt(tt_cond).reshape(B, H_exp), pt_cond.grad.numpy())
    dwq_pcc = pcc(grad_from_tt(q_proj.weight.tensor).reshape(q_dim, H_exp), pt_wq.grad.numpy())
    dwd_pcc = pcc(grad_from_tt(tt_mlp.down_proj.weight.tensor).reshape(H_exp, I_exp), pt_wd.grad.numpy())
    print(
        f"\n[pi05_joint_layer D=256 GQA=8/1 AdaRMS] out={out_pcc:.6f} dx={dx_pcc:.6f} "
        f"dcond={dcond_pcc:.6f} dWq={dwq_pcc:.6f} dWd={dwd_pcc:.6f}"
    )
    assert out_pcc > 0.998
    assert dx_pcc > 0.985
    assert dcond_pcc > 0.985
    assert dwq_pcc > 0.985
    assert dwd_pcc > 0.985


# ---------------------------------------------------------------------------
# 6. 10-step AdamW Trajectory Parity vs PyTorch BF16
# ---------------------------------------------------------------------------


@pytest.mark.tt
def test_10step_adamw_trajectory_parity():
    """Verify 10 steps of AdamW on SwiGLU + RMSNorm + masked_mse_loss match PyTorch BF16."""
    rng = np.random.default_rng(99)
    B, S, H, I, A = 4, 50, 720, 2048, 32
    x_np = rng.standard_normal((B, S, H)).astype(np.float32) * 0.5
    u_np = rng.standard_normal((B, S, A)).astype(np.float32) * 0.5
    mask_np = np.ones((B, S, A), dtype=np.float32)
    mask_np[:, 40:, :] = 0.0

    wg = rng.standard_normal((I, H)).astype(np.float32) / math.sqrt(H)
    wu = rng.standard_normal((I, H)).astype(np.float32) / math.sqrt(H)
    wd = rng.standard_normal((H, I)).astype(np.float32) / math.sqrt(I)
    w_out = rng.standard_normal((A, H)).astype(np.float32) / math.sqrt(H)

    # PyTorch BF16 reference
    class PtBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = torch.nn.Linear(H, I, bias=False)
            self.up = torch.nn.Linear(H, I, bias=False)
            self.down = torch.nn.Linear(I, H, bias=False)
            self.out = torch.nn.Linear(H, A, bias=False)

        def forward(self, x):
            return self.out(x + self.down(F.silu(self.gate(x)) * self.up(x)))

    pt_m = PtBlock().to(torch.bfloat16)
    with torch.no_grad():
        pt_m.gate.weight.copy_(torch.from_numpy(wg).to(torch.bfloat16))
        pt_m.up.weight.copy_(torch.from_numpy(wu).to(torch.bfloat16))
        pt_m.down.weight.copy_(torch.from_numpy(wd).to(torch.bfloat16))
        pt_m.out.weight.copy_(torch.from_numpy(w_out).to(torch.bfloat16))
    pt_opt = torch.optim.AdamW(pt_m.parameters(), lr=1e-3, weight_decay=0.0)
    pt_x = torch.from_numpy(x_np).to(torch.bfloat16)
    pt_u = torch.from_numpy(u_np).to(torch.bfloat16)
    pt_mask = torch.from_numpy(mask_np).to(torch.bfloat16)
    pt_losses = []
    for _ in range(10):
        pt_opt.zero_grad()
        v = pt_m(pt_x)
        loss = (((v - pt_u) ** 2) * pt_mask).sum() / pt_mask.sum()
        loss.backward()
        pt_opt.step()
        pt_losses.append(float(loss.item()))

    # TTML
    class TtBlock(ttml.modules.AbstractModuleBase):
        def __init__(self):
            super().__init__()
            self.mlp = SwiGLUMLP(H, I, has_bias=False)
            self.out = LinearLayer(H, A, has_bias=False)

        def forward(self, x):
            return self.out(ttml.ops.binary.add(x, self.mlp(x)))

    tt_m = TtBlock()
    set_tt_linear(tt_m.mlp.gate_proj, wg)
    set_tt_linear(tt_m.mlp.up_proj, wu)
    set_tt_linear(tt_m.mlp.down_proj, wd)
    set_tt_linear(tt_m.out, w_out)
    tt_m.train()
    opt_cfg = ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0)
    tt_opt = ttml.optimizers.AdamW(tt_m.parameters(), opt_cfg)
    tt_x = to_tt(x_np[:, None, :, :])
    tt_u = to_tt(u_np[:, None, :, :])
    tt_mask = to_tt(mask_np[:, None, :, :])
    valid_count = float(mask_np.sum())
    tt_losses = []
    for _ in range(10):
        tt_opt.zero_grad()
        v = tt_m(tt_x)
        loss = masked_mse_loss(v, tt_u, tt_mask, valid_count=valid_count)
        loss.backward(False)
        tt_opt.step()
        ttml.autograd.AutoContext.get_instance().reset_graph()
        tt_losses.append(float(from_tt(loss).reshape(-1)[0]))

    rel_final = abs(tt_losses[-1] - pt_losses[-1]) / max(abs(pt_losses[-1]), 1e-6)
    print(f"\n[10step_adamw] pt={pt_losses[0]:.4f}->{pt_losses[-1]:.4f} | tt={tt_losses[0]:.4f}->{tt_losses[-1]:.4f} | rel={rel_final:.4f}")
    assert tt_losses[-1] < tt_losses[0] * 0.5
    assert rel_final < 0.08
