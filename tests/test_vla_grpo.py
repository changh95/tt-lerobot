"""Track 3C Blackhole Verification: VLA RL Post-Training (GRPO) on Tenstorrent Blackhole.

Verifies:
  1. ``test_grpo_surrogate_and_kl_gradient_parity`` (Chip 0):
     Exact analytical gradient parity (PCC >= 0.999) of ``grpo_action_chunk_loss_ttml``
     (clipped GRPO ratio + KL-to-SFT-reference anchor) against pure PyTorch FP32 autograd,
     covering positive/negative advantages and clipped/unclipped ratios.
  2. ``test_act_pusht_live_grpo_posttraining`` (Chip 0):
     Runs live closed-loop stochastic rollouts of our Blackhole-trained ``ACTPolicy``
     (``outputs/act_pusht_bb_4chip/pretrained_model``) in headless ``gym_pusht/PushT-v0``,
     computes GRPO group advantages across G=4 rollouts, updates the Blackhole ``ACTTTML``
     weights via AdamW, and verifies finite rewards, non-zero KL drift from SFT reference,
     and clean native LeRobot checkpoint export!
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import ttml
import ttnn

from tt_lerobot.rl.grpo_vla import (
    VLAGRPOConfig,
    compute_group_advantages,
    grpo_action_chunk_loss_ttml,
    run_act_pusht_grpo_posttraining,
)

pytestmark = pytest.mark.tt

REPO_ROOT = Path(__file__).resolve().parents[1]
ACT_PUSHT_CKPT = REPO_ROOT / "outputs" / "act_pusht_bb_4chip" / "pretrained_model"


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    ac, bc = af - af.mean(), bf - bf.mean()
    d = np.linalg.norm(ac) * np.linalg.norm(bc)
    return 1.0 if d == 0 else float(np.dot(ac, bc) / d)


def test_grpo_surrogate_and_kl_gradient_parity():
    ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
    try:
        rng = np.random.default_rng(123)
        B, T, D = 8, 16, 2
        std = 0.1
        clip_eps = 0.2
        kl_beta = 0.05

        mu_np = rng.normal(0.0, 0.3, (B, 1, T, D)).astype(np.float32)
        old_np = mu_np + rng.normal(0.0, 0.03, (B, 1, T, D)).astype(np.float32)
        ref_np = rng.normal(0.0, 0.3, (B, 1, T, D)).astype(np.float32)
        act_np = old_np + rng.normal(0.0, std, (B, 1, T, D)).astype(np.float32)
        rewards = np.array([0.2, 0.8, 0.5, 0.9, 0.1, 0.7, 0.3, 0.6], dtype=np.float32)
        adv_np = compute_group_advantages(rewards)

        # PyTorch FP32 reference
        mu_pt = torch.tensor(mu_np, requires_grad=True)
        act_pt = torch.tensor(act_np)
        old_pt = torch.tensor(old_np)
        ref_pt = torch.tensor(ref_np)
        adv_pt = torch.tensor(adv_np)
        inv_var = 1.0 / (std ** 2)
        scale = 1.0 / float(T * D)
        logp_new = -0.5 * inv_var * scale * ((act_pt - mu_pt) ** 2).sum(dim=(1, 2, 3))
        logp_old = -0.5 * inv_var * scale * ((act_pt - old_pt) ** 2).sum(dim=(1, 2, 3))
        ratio = torch.exp(torch.clamp(logp_new - logp_old, -5.0, 5.0))
        surr = torch.minimum(ratio * adv_pt, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_pt)
        pt_loss = -surr.mean() + 0.5 * kl_beta * inv_var * ((mu_pt - ref_pt) ** 2).mean()
        pt_loss.backward()

        # Blackhole TTML
        mu_tt = ttml.autograd.Tensor.from_numpy(mu_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        mu_tt.set_requires_grad(True)
        tt_loss, pg_v, kl_v = grpo_action_chunk_loss_ttml(
            mu_tt,
            ttml.autograd.Tensor.from_numpy(act_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
            ttml.autograd.Tensor.from_numpy(old_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
            ttml.autograd.Tensor.from_numpy(ref_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
            ttml.autograd.Tensor.from_numpy(adv_np.reshape(B, 1, 1, 1), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
            action_std=std,
            clip_eps=clip_eps,
            kl_beta=kl_beta,
        )
        tt_loss.backward(False)
        tt_grad = ttnn.to_torch(mu_tt.get_grad()).float().numpy()
        tt_l = float(tt_loss.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
        ttml.autograd.AutoContext.get_instance().reset_graph()

        g_pcc = _pcc(tt_grad, mu_pt.grad.detach().numpy())
        print(f"\n[GRPO Parity] loss pt={pt_loss.item():.5f} tt={tt_l:.5f} | grad PCC={g_pcc:.6f} (pg={pg_v:.4f}, kl={kl_v:.4f})")
        assert abs(float(pt_loss.item()) - tt_l) < 1e-2
        assert g_pcc >= 0.999
    finally:
        ttml.close_device_mesh()


def test_act_pusht_live_grpo_posttraining(tmp_path: Path):
    if not ACT_PUSHT_CKPT.is_dir():
        pytest.skip("outputs/act_pusht_bb_4chip/pretrained_model not found")
    out_dir = tmp_path / "act_pusht_grpo"
    res = run_act_pusht_grpo_posttraining(
        ACT_PUSHT_CKPT,
        VLAGRPOConfig(
            group_size=4,
            num_iterations=2,
            update_epochs=2,
            batch_size=8,
            action_std=0.06,
            kl_beta=0.05,
            lr=3e-5,
            max_episode_steps=96,
            n_action_steps=8,
            seed=42,
        ),
        output_dir=out_dir,
    )
    print(f"\n[Live PushT GRPO] {res}")
    assert len(res["iterations"]) == 2
    assert all(np.isfinite(it["mean_reward"]) for it in res["iterations"])
    assert (out_dir / "pretrained_model" / "model.safetensors").is_file()
    # Verify second iteration has non-zero KL divergence proving weights actually moved via GRPO!
    assert res["iterations"][-1]["kl_loss"] > 0.0
