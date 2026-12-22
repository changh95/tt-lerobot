"""Priority 4 Blackhole verification suite: Robometer-4B, TOPReward, and 4-chip tt-lerobot-score.

Runs on Tenstorrent QuietBox 2 (Blackhole p300c, 4 chips):
  1. ``test_robometer_4b_blackhole_parity``: Native Blackhole ``ttnn`` ``Robometer-4B``
     (with windowed ViT padding mask + 36-layer Qwen3-VL prefill) vs PyTorch CPU on real
     ``lerobot/svla_so101_pickplace`` frames. Asserts progress & success PCC >= 0.995,
     MAE <= 0.015, and significant single-chip speedup.
  2. ``test_topreward_zero_shot_blackhole_parity``: Native Blackhole ``ttnn`` zero-shot
     ``TOPReward`` (``Qwen/Qwen3-VL-4B-Instruct``, full BF16 + windowed ViT + exact BF16
     ``lm_head``) vs PyTorch CPU on real video prefixes. Asserts close log-prob parity
     (MAE <= 0.50 nats, PCC >= 0.80) and significant speedup.
  3. ``test_tt_lerobot_score_4chip_episode_parallel``: End-to-end ``tt-lerobot-score`` CLI
     across all 4 QuietBox 2 Blackhole chips (Chips 0..3) scoring 4 real episodes of
     ``lerobot/svla_so101_pickplace`` into native LeRobot ``scores/<name>.parquet`` +
     ``scores/<name>_info.json``, verifying ``list_scores``, ``load_episode_scores``, and
     measuring 1-chip vs 4-chip throughput scaling.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.tt

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_on_chip(chip_id: int, code: str, timeout: int = 300) -> dict:
    cmd = (
        f"source {REPO_ROOT}/scripts/tt_env.sh 1chip {chip_id} && "
        f"source {REPO_ROOT}/.venv/bin/activate && "
        f"python -"
    )
    proc = subprocess.run(
        ["bash", "-lc", cmd],
        input=code,
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Chip {chip_id} subprocess failed (rc={proc.returncode}):\n"
            f"--- STDOUT ---\n{proc.stdout[-4000:]}\n--- STDERR ---\n{proc.stderr[-4000:]}"
        )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:") :])
    raise AssertionError(f"No RESULT_JSON line found.\nSTDOUT tail:\n{proc.stdout[-2000:]}")


def test_robometer_4b_blackhole_parity() -> None:
    code = textwrap.dedent(
        """
        import json, time
        import torch
        from lerobot.datasets import LeRobotDataset
        from lerobot.rewards.robometer.configuration_robometer import RobometerConfig
        from lerobot.rewards.robometer.modeling_robometer import RobometerRewardModel
        from lerobot.rewards.robometer.processor_robometer import make_robometer_pre_post_processors
        from tt_lerobot.rewards.robometer_ttnn import attach_tt_robometer

        ds = LeRobotDataset("lerobot/svla_so101_pickplace", episodes=[0])
        task = ds.meta.tasks.index[0]
        ep = ds.meta.episodes[0]
        n_frames = int(ep["dataset_to_index"]) - int(ep["dataset_from_index"])
        # Build 4 prefixes spanning episode start -> 33% -> 66% -> end
        prefix_ends = [n_frames // 6, n_frames // 3, (2 * n_frames) // 3, n_frames - 1]
        prefixes = []
        for end in prefix_ends:
            idx = torch.linspace(0, end, 4).long().tolist()
            prefixes.append(torch.stack([ds[i]["observation.images.up"] for i in idx], dim=0))
        prefixes_t = torch.stack(prefixes, dim=0)  # [4, 4, C, H, W]

        cfg = RobometerConfig.from_pretrained("lerobot/Robometer-4B")
        cfg.device = "cpu"
        cfg.image_key = "observation.images.up"
        cfg.num_subsampled_frames = 4
        model = RobometerRewardModel.from_pretrained("lerobot/Robometer-4B", config=cfg)
        model.eval()
        pre, _ = make_robometer_pre_post_processors(cfg)
        encoded = pre({"observation.images.up": prefixes_t, "task": task})

        t0 = time.perf_counter()
        with torch.no_grad():
            pt_out = model.predict_progress(encoded)
        cpu_s = time.perf_counter() - t0
        pt_prog = pt_out.progress[:, -1].float().cpu()
        pt_succ = pt_out.success_probability[:, -1].float().cpu()

        engine = attach_tt_robometer(model)
        try:
            # Warmup 1 prefix to JIT/populate kernels
            enc_warm = pre({"observation.images.up": prefixes_t[:1], "task": task})
            with torch.no_grad():
                _ = model.predict_progress(enc_warm)

            t0 = time.perf_counter()
            with torch.no_grad():
                tt_out = model.predict_progress(encoded)
            tt_s = time.perf_counter() - t0
            tt_prog = tt_out.progress[:, -1].float().cpu()
            tt_succ = tt_out.success_probability[:, -1].float().cpu()
        finally:
            engine.close()

        prog_pcc = float(torch.corrcoef(torch.stack([pt_prog, tt_prog]))[0, 1])
        prog_mae = float((pt_prog - tt_prog).abs().mean())
        succ_pcc = float(torch.corrcoef(torch.stack([pt_succ, tt_succ]))[0, 1])
        succ_mae = float((pt_succ - tt_succ).abs().mean())

        res = {
            "pt_prog": [round(x, 4) for x in pt_prog.tolist()],
            "tt_prog": [round(x, 4) for x in tt_prog.tolist()],
            "pt_succ": [round(x, 4) for x in pt_succ.tolist()],
            "tt_succ": [round(x, 4) for x in tt_succ.tolist()],
            "prog_pcc": prog_pcc,
            "prog_mae": prog_mae,
            "succ_pcc": succ_pcc,
            "succ_mae": succ_mae,
            "cpu_s": cpu_s,
            "tt_s": tt_s,
            "speedup": cpu_s / max(tt_s, 1e-6),
        }
        print("RESULT_JSON:" + json.dumps(res), flush=True)
        """
    )
    res = _run_on_chip(0, code, timeout=300)
    print(f"\n[Robometer-4B Chip 0] {json.dumps(res, indent=2)}")
    assert res["prog_pcc"] >= 0.995, f"Progress PCC too low: {res['prog_pcc']}"
    assert res["prog_mae"] <= 0.015, f"Progress MAE too high: {res['prog_mae']}"
    assert res["succ_pcc"] >= 0.995, f"Success PCC too low: {res['succ_pcc']}"
    assert res["succ_mae"] <= 0.015, f"Success MAE too high: {res['succ_mae']}"
    assert res["speedup"] >= 5.0, f"Expected >=5x speedup over CPU, got {res['speedup']:.2f}x"


def test_topreward_zero_shot_blackhole_parity() -> None:
    code = textwrap.dedent(
        """
        import json, time
        import torch
        from lerobot.datasets import LeRobotDataset
        from lerobot.rewards.topreward.configuration_topreward import TOPRewardConfig
        from lerobot.rewards.topreward.modeling_topreward import TOPRewardModel
        from lerobot.rewards.topreward.processor_topreward import make_topreward_pre_post_processors
        from tt_lerobot.rewards.topreward_ttnn import attach_tt_topreward

        ds = LeRobotDataset("lerobot/svla_so101_pickplace", episodes=[0])
        task = ds.meta.tasks.index[0]
        indices = [0, 75, 150, 225, 302]
        frames = torch.stack([ds[i]["observation.images.up"] for i in indices], dim=0)

        cfg_f = TOPRewardConfig(
            vlm_name="Qwen/Qwen3-VL-4B-Instruct",
            image_key="observation.images.up",
            device="cpu",
            add_chat_template=False,
        )
        cfg_t = TOPRewardConfig(
            vlm_name="Qwen/Qwen3-VL-4B-Instruct",
            image_key="observation.images.up",
            device="cpu",
            add_chat_template=True,
        )
        tr = TOPRewardModel(cfg_f)
        tr.eval()
        pre_f, _ = make_topreward_pre_post_processors(cfg_f)
        pre_t, _ = make_topreward_pre_post_processors(cfg_t)
        batch_f = pre_f({"observation.images.up": frames, "task": task})
        batch_t = pre_t({"observation.images.up": frames, "task": task})

        t0 = time.perf_counter()
        with torch.no_grad():
            pt_lp_f = tr.compute_log_probability(batch_f).float().cpu()
        cpu_s = time.perf_counter() - t0
        with torch.no_grad():
            pt_lp_t = tr.compute_log_probability(batch_t).float().cpu()

        engine = attach_tt_topreward(tr)
        try:
            # Warmup on first prefix
            warm_b = pre_f({"observation.images.up": frames[:2], "task": task})
            with torch.no_grad():
                _ = tr.compute_log_probability(warm_b)

            t0 = time.perf_counter()
            with torch.no_grad():
                tt_lp_f = tr.compute_log_probability(batch_f).float().cpu()
            tt_s = time.perf_counter() - t0
            with torch.no_grad():
                tt_lp_t = tr.compute_log_probability(batch_t).float().cpu()
        finally:
            engine.close()

        mae_f = float((pt_lp_f - tt_lp_f).abs().mean())
        pcc_f = float(torch.corrcoef(torch.stack([pt_lp_f, tt_lp_f]))[0, 1])
        mae_t = float((pt_lp_t - tt_lp_t).abs().mean())
        res = {
            "chat_false_pt": [round(x, 4) for x in pt_lp_f.tolist()],
            "chat_false_tt": [round(x, 4) for x in tt_lp_f.tolist()],
            "chat_false_mae": mae_f,
            "chat_false_pcc": pcc_f,
            "chat_true_pt": [round(x, 4) for x in pt_lp_t.tolist()],
            "chat_true_tt": [round(x, 4) for x in tt_lp_t.tolist()],
            "chat_true_mae": mae_t,
            "cpu_s": cpu_s,
            "tt_s": tt_s,
            "speedup": cpu_s / max(tt_s, 1e-6),
        }
        print("RESULT_JSON:" + json.dumps(res), flush=True)
        """
    )
    res = _run_on_chip(0, code, timeout=300)
    print(f"\n[TOPReward Chip 0] {json.dumps(res, indent=2)}")
    assert res["chat_false_mae"] <= 0.45, f"TOPReward (chat=False) MAE too high: {res['chat_false_mae']}"
    assert res["chat_false_pcc"] >= 0.80, f"TOPReward (chat=False) PCC too low: {res['chat_false_pcc']}"
    assert res["chat_true_mae"] <= 0.15, f"TOPReward (chat=True) MAE too high: {res['chat_true_mae']}"
    assert res["speedup"] >= 5.0, f"Expected >=5x speedup over CPU, got {res['speedup']:.2f}x"


def test_tt_lerobot_score_4chip_episode_parallel(tmp_path: Path) -> None:
    from lerobot.datasets import (
        LeRobotDataset,
        list_scores,
        load_episode_scores,
        load_scores_info,
    )

    # Create a clean symlinked dataset view in tmp_path so HF cache is untouched
    base_ds = LeRobotDataset("lerobot/svla_so101_pickplace", episodes=[0, 1, 2, 3])
    src_root = base_ds.root

    def _make_ds_view(name: str) -> Path:
        root = tmp_path / name
        root.mkdir(parents=True, exist_ok=True)
        for sub in ("data", "videos", "meta"):
            (root / sub).symlink_to(src_root / sub)
        return root

    root_1c = _make_ds_view("ds_1chip")
    root_4c = _make_ds_view("ds_4chip")

    # 1. Measure 1-chip baseline across 4 episodes (24 sampled prefixes/ep = 96 prefixes on Chip 0)
    cmd_1c = (
        f"source {REPO_ROOT}/scripts/tt_env.sh 1chip 0 && "
        f"source {REPO_ROOT}/.venv/bin/activate && "
        f"tt-lerobot-score --model_type robometer --model_path lerobot/Robometer-4B "
        f"--repo_id lerobot/svla_so101_pickplace --root {root_1c} "
        f"--image_key observation.images.up --episodes 0,1,2,3 "
        f"--num_subsampled_frames 4 --num_samples 24 --num_chips 1 --overwrite"
    )
    t0 = time.perf_counter()
    p1 = subprocess.run(["bash", "-lc", cmd_1c], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=300)
    wall_1c = time.perf_counter() - t0
    assert p1.returncode == 0, f"1-chip CLI failed:\n{p1.stdout[-2000:]}\n{p1.stderr[-2000:]}"

    # 2. Run 4-chip episode-parallel across ALL 4 QuietBox 2 chips (Chips 0, 1, 2, 3) simultaneously!
    cmd_4c = (
        f"source {REPO_ROOT}/.venv/bin/activate && "
        f"tt-lerobot-score --model_type robometer --model_path lerobot/Robometer-4B "
        f"--repo_id lerobot/svla_so101_pickplace --root {root_4c} "
        f"--image_key observation.images.up --episodes 0,1,2,3 "
        f"--num_subsampled_frames 4 --num_samples 24 --num_chips 4 --overwrite"
    )
    t0 = time.perf_counter()
    p4 = subprocess.run(["bash", "-lc", cmd_4c], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=300)
    wall_4c = time.perf_counter() - t0
    assert p4.returncode == 0, f"4-chip CLI failed:\n{p4.stdout[-2000:]}\n{p4.stderr[-2000:]}"
    print(f"\n[tt-lerobot-score 4 episodes x 24 prefixes] 1-chip wall={wall_1c:.2f}s | 4-chip wall={wall_4c:.2f}s | wall_scaling={wall_1c/wall_4c:.2f}x")
    print("1-chip log:", [l for l in p1.stdout.splitlines() if "tt-lerobot-score" in l][-2:])
    print("4-chip log:", [l for l in p4.stdout.splitlines() if "tt-lerobot-score" in l or "[chip=" in l][-6:])

    # 3. Verify native LeRobot score artifacts & exact parity between 1-chip and 4-chip outputs
    ds_1c = LeRobotDataset("lerobot/svla_so101_pickplace", root=root_1c, episodes=[0, 1, 2, 3])
    ds_4c = LeRobotDataset("lerobot/svla_so101_pickplace", root=root_4c, episodes=[0, 1, 2, 3])
    assert "robometer" in list_scores(ds_4c)
    info = load_scores_info(ds_4c, "robometer")
    prog_key = "robometer.progress"
    succ_key = "robometer.success_probability"
    assert prog_key in info["signals"] and succ_key in info["signals"]

    for ep in (0, 1, 2, 3):
        s1 = load_episode_scores(ds_1c, "robometer", ep)
        s4 = load_episode_scores(ds_4c, "robometer", ep)
        ep_len = int(ds_4c.meta.episodes[ep]["length"])
        assert len(s4[prog_key]) == ep_len
        assert len(s4[succ_key]) == ep_len
        max_diff = float(abs(s1[prog_key] - s4[prog_key]).max())
        print(
            f"  ep={ep} len={ep_len} prog=[{float(s4[prog_key][0]):.3f} -> {float(s4[prog_key][-1]):.3f}] "
            f"succ=[{float(s4[succ_key][0]):.3f} -> {float(s4[succ_key][-1]):.3f}] "
            f"1c_vs_4c_max_diff={max_diff:.6f}"
        )
        assert max_diff < 1e-4, f"1-chip vs 4-chip mismatch on ep {ep}: {max_diff}"
        assert float(s4[prog_key][-1]) > float(s4[prog_key][0]), f"Progress did not increase on ep {ep}"

    # 4-chip must beat 1-chip wall time (even including 4-process model load overhead!)
    assert wall_4c < wall_1c, f"Expected 4-chip ({wall_4c:.2f}s) faster than 1-chip ({wall_1c:.2f}s)"
