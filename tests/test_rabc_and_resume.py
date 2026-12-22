"""Milestone 3 Hardware Test: Closed-Loop Blackhole Robometer-4B -> RABC -> GradAccum -> Resume -> JSONL.

Verifies the complete production Blackhole training loop:
  1. Unit parity of ``apply_sample_weights_to_loss_mask`` against upstream PyTorch
     ``(per_sample_loss * sample_weights).mean()``.
  2. Real Blackhole ``tt-lerobot-score`` (``Robometer-4B`` on Chip 0) writing native
     ``scores/robometer.parquet`` into a symlinked local dataset view.
  3. Real Blackhole ``tt-lerobot-train`` (SmolVLA) consuming ``--rabc_score_name robometer``
     with ``--grad_accum_steps 2``, ``--save_freq 6``, ``--steps 12``, writing structured
     ``metrics.jsonl`` and periodic resumable checkpoints.
  4. Real Blackhole ``--resume_from checkpoint_step_000006`` resuming weights, ``ttml``
     AdamW moments, step counter, cosine LR schedule, and RNG for steps 7..12, proving
     exact step-7 loss continuity and tight trajectory parity against the uninterrupted run.

Run on QuietBox 2:
  pytest tests/test_rabc_and_resume.py -v -s
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tt_lerobot.train.train_utils import apply_sample_weights_to_loss_mask

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_rabc_weighted_mask_matches_upstream_formula():
    rng = np.random.default_rng(123)
    b, t, d = 8, 50, 32
    pred = rng.standard_normal((b, 1, t, d)).astype(np.float32)
    target = rng.standard_normal((b, 1, t, d)).astype(np.float32)
    mask = np.zeros((b, 1, t, d), dtype=np.float32)
    # Varying valid lengths per sample (e.g. episode-end action_is_pad + action_dim=6)
    for i in range(b):
        valid_steps = max(5, t - i * 5)
        mask[i, 0, :valid_steps, :6] = 1.0
    weights = np.array([0.0, 0.4, 1.2, 1.2, 0.0, 0.8, 1.2, 1.2], dtype=np.float32)

    # Upstream lerobot_train.py formula: (per_sample_loss * sample_weights).mean()
    sq = (pred - target) ** 2
    per_sample_loss = (sq * mask).sum(axis=(1, 2, 3)) / np.maximum(mask.sum(axis=(1, 2, 3)), 1.0)
    expected = float((per_sample_loss * weights).mean())

    # Our masked_mse_loss formulation (1-chip and 4-chip DDP)
    for dp_size in (1, 4):
        w_mask, valid_per_shard = apply_sample_weights_to_loss_mask(mask, weights, dp_size=dp_size)
        local_b = b // dp_size
        shard_losses = []
        for s in range(dp_size):
            sl = slice(s * local_b, (s + 1) * local_b)
            shard_loss = float((sq[sl] * w_mask[sl]).sum() / valid_per_shard)
            shard_losses.append(shard_loss)
        actual = float(np.mean(shard_losses))
        assert abs(actual - expected) < 1e-5, f"dp={dp_size}: actual={actual} vs expected={expected}"


@pytest.mark.tt
def test_closed_loop_robometer_rabc_grad_accum_and_resume(tmp_path: Path):
    from lerobot.datasets import LeRobotDataset, list_scores

    # 1. Symlinked local view of lerobot/svla_so101_pickplace (HF cache untouched)
    base_ds = LeRobotDataset("lerobot/svla_so101_pickplace", episodes=[0])
    ds_root = tmp_path / "so101_scored"
    ds_root.mkdir(parents=True, exist_ok=True)
    for sub in ("data", "videos", "meta"):
        (ds_root / sub).symlink_to(base_ds.root / sub)

    # 2. Score Episode 0 with Blackhole Robometer-4B via tt-lerobot-score (Chip 0)
    score_cmd = (
        f"source {REPO_ROOT}/scripts/tt_env.sh 1chip 0 && "
        f"source {REPO_ROOT}/.venv/bin/activate && "
        f"tt-lerobot-score --model_type robometer --model_path lerobot/Robometer-4B "
        f"--repo_id lerobot/svla_so101_pickplace --root {ds_root} "
        f"--image_key observation.images.up --episodes 0 "
        f"--num_subsampled_frames 4 --num_samples 16 --num_chips 1 --overwrite"
    )
    ps = subprocess.run(["bash", "-lc", score_cmd], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=300)
    assert ps.returncode == 0, f"tt-lerobot-score failed:\n{ps.stdout[-2000:]}\n{ps.stderr[-2000:]}"

    scored_ds = LeRobotDataset("lerobot/svla_so101_pickplace", root=ds_root, episodes=[0])
    assert "robometer" in list_scores(scored_ds)

    # 3. Uninterrupted 12-step SmolVLA run with RABC + grad_accum=2 + save_freq=6 on Blackhole Chip 0
    cache_file = tmp_path / "smolvla_ep0_cache.pt"
    run_full_dir = tmp_path / "run_full"
    rename_arg = '\'{"observation.images.up": "observation.images.camera1", "observation.images.side": "observation.images.camera2"}\''
    common_flags = (
        f"--dataset.repo_id lerobot/svla_so101_pickplace --dataset.root {ds_root} "
        f"--policy.path lerobot/smolvla_base --episodes 0 "
        f"--rename_map {rename_arg} --empty_cameras 1 "
        f"--chips 1 --batch_size 4 --grad_accum_steps 2 --steps 12 --log_interval 3 "
        f"--cache_vision --cache_file {cache_file} --max_cached_samples 64 "
        f"--rabc_score_name robometer --seed 42 --no_verify_export"
    )

    cmd_full = (
        f"source {REPO_ROOT}/scripts/tt_env.sh 1chip 0 && "
        f"source {REPO_ROOT}/.venv/bin/activate && "
        f"tt-lerobot-train {common_flags} --save_freq 6 --output_dir {run_full_dir}"
    )
    pf = subprocess.run(["bash", "-lc", cmd_full], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=300)
    assert pf.returncode == 0, f"Full RABC train failed:\n{pf.stdout[-2000:]}\n{pf.stderr[-2000:]}"

    ckpt6 = run_full_dir / "checkpoint_step_000006"
    assert (ckpt6 / "training_state.safetensors").is_file()
    assert (ckpt6 / "training_state.json").is_file()
    assert (ckpt6 / "pretrained_model" / "model.safetensors").is_file()

    # Check JSONL metrics log
    jsonl_lines = [json.loads(line) for line in (run_full_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert len(jsonl_lines) == 12
    assert all("rabc_mean_weight" in row and row["effective_batch_size"] == 8 for row in jsonl_lines)

    full_summary = json.loads((run_full_dir / "train_summary.json").read_text())
    assert full_summary["rabc_stats"]["signal_name"] == "robometer.progress"
    full_losses = full_summary["loss_history"]
    assert len(full_losses) == 12

    # 4. Resume from step 6 -> step 12 in a brand-new output directory & verify continuity!
    run_res_dir = tmp_path / "run_resumed"
    cmd_res = (
        f"source {REPO_ROOT}/scripts/tt_env.sh 1chip 0 && "
        f"source {REPO_ROOT}/.venv/bin/activate && "
        f"tt-lerobot-train {common_flags} --resume_from {ckpt6} --output_dir {run_res_dir}"
    )
    pr = subprocess.run(["bash", "-lc", cmd_res], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=300)
    assert pr.returncode == 0, f"Resumed train failed:\n{pr.stdout[-2000:]}\n{pr.stderr[-2000:]}"

    res_summary = json.loads((run_res_dir / "train_summary.json").read_text())
    assert res_summary["start_step"] == 6
    res_losses = res_summary["loss_history"]
    assert len(res_losses) == 6

    step7_diff = abs(res_losses[0] - full_losses[6])
    max_traj_diff = max(abs(a - b) for a, b in zip(res_losses, full_losses[6:], strict=True))
    print(
        f"\n[RABC+GradAccum+Resume] signal={full_summary['rabc_stats']['signal_name']} "
        f"full[6..11]={[round(x, 5) for x in full_losses[6:]]} "
        f"resumed[6..11]={[round(x, 5) for x in res_losses]} "
        f"step7_diff={step7_diff:.6f} max_traj_diff={max_traj_diff:.6f}"
    )
    # Step 7 (first resumed forward before any stochastic-rounding AdamW step) must match identically!
    assert step7_diff < 1e-4, f"Step 7 loss mismatch after resume: {step7_diff}"
    # Remaining steps track tightly within BF16 stochastic rounding tolerance
    assert max_traj_diff < 0.03, f"Post-resume loss trajectory drifted too far: {max_traj_diff}"
