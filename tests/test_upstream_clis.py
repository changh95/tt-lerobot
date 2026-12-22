"""FC-2 Hardware Verification: Upstream-Identical CLIs & 2-Chip Blackhole Robometer+GRPO Loop.

Verifies on Tenstorrent QuietBox 2:
  1. ``test_upstream_eval_cli_recording_and_temporal_ensemble`` (Chip 0):
     Runs exact upstream ``tt-lerobot-eval --policy.path=... --env.type=pusht
     --eval.n_episodes=1 --eval.batch_size=1 --eval.max_episode_steps=20
     --eval.recording=true --policy.temporal_ensemble_coeff=0.01`` on Blackhole Chip 0.
  2. ``test_upstream_rollout_cli_local_blackhole_sim_robot`` (Chip 0):
     Runs exact upstream ``tt-lerobot-rollout --robot.type=sim --robot.env.type=pusht
     --policy.path=... --inference.type=sync --duration=2 --fps=10`` on Blackhole Chip 0.
  3. ``test_grpo_cli_closed_loop_robometer_2chip`` (Chip 0 Policy + Chip 1 Robometer-4B):
     Runs ``tt-lerobot-grpo --reward_source robometer --robometer_chip 1`` executing live
     Blackhole ACT rollouts + Blackhole Robometer-4B progress rewards + Blackhole TTML GRPO updates.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.tt

REPO_ROOT = Path(__file__).resolve().parents[1]
ACT_CKPT = REPO_ROOT / "outputs" / "act_pusht_bb_4chip" / "pretrained_model"


def _run_cmd(mode: str, cmd: str, timeout: int = 240) -> subprocess.CompletedProcess:
    full = f"source {REPO_ROOT}/scripts/tt_env.sh {mode} && SDL_VIDEODRIVER=dummy {cmd}"
    proc = subprocess.run(["bash", "-lc", full], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise AssertionError(f"Command failed rc={proc.returncode}:\nSTDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}")
    return proc


def test_upstream_eval_cli_recording_and_temporal_ensemble(tmp_path: Path) -> None:
    if not ACT_CKPT.is_dir():
        pytest.skip(f"ACT checkpoint not found at {ACT_CKPT}")
    bin_dir = Path(sys.executable).parent
    out_dir = tmp_path / "eval_upstream"
    cmd = (
        f"{bin_dir / 'tt-lerobot-eval'} "
        f"--policy.path={ACT_CKPT} --policy.temporal_ensemble_coeff=0.01 --policy.n_action_steps=1 "
        f"--env.type=pusht --eval.n_episodes=1 --eval.batch_size=1 --eval.max_episode_steps=20 "
        f"--eval.recording=true --output_dir={out_dir}"
    )
    _run_cmd("1chip 0", cmd, timeout=180)
    info = json.loads((out_dir / "eval_info.json").read_text())
    print(f"\n[FC-2 Upstream Eval] engine={info['tt_engine']} overall={info['overall']}")
    assert info["tt_engine"] == "ttml"
    assert info["overall"]["n_episodes"] == 1
    assert (out_dir / "recordings").is_dir()


def test_upstream_rollout_cli_local_blackhole_sim_robot(tmp_path: Path) -> None:
    if not ACT_CKPT.is_dir():
        pytest.skip(f"ACT checkpoint not found at {ACT_CKPT}")
    bin_dir = Path(sys.executable).parent
    cmd = (
        f"{bin_dir / 'tt-lerobot-rollout'} "
        f"--robot.type=sim --robot.env.type=pusht "
        f"--policy.path={ACT_CKPT} --inference.type=sync "
        f"--rename_map='{{\"observation.images.image\": \"observation.image\"}}' "
        f"--fps=10 --duration=2 --display_data=false"
    )
    proc = _run_cmd("1chip 0", cmd, timeout=180)
    print(f"\n[FC-2 Upstream Rollout SimRobot] rc={proc.returncode}")
    assert "Rollout finished" in (proc.stdout + proc.stderr)


@pytest.mark.multichip
def test_grpo_cli_closed_loop_robometer_2chip(tmp_path: Path) -> None:
    if not ACT_CKPT.is_dir():
        pytest.skip(f"ACT checkpoint not found at {ACT_CKPT}")
    bin_dir = Path(sys.executable).parent
    out_dir = tmp_path / "grpo_rbm"
    cmd = (
        f"{bin_dir / 'tt-lerobot-grpo'} "
        f"--checkpoint_path={ACT_CKPT} --output_dir={out_dir} "
        f"--reward_source=robometer --robometer_chip=1 --robometer_max_frames=4 "
        f"--group_size=2 --num_iterations=1 --update_epochs=1 --batch_size=4 "
        f"--max_episode_steps=16 --n_action_steps=8"
    )
    _run_cmd("1chip 0", cmd, timeout=240)
    summary = json.loads((out_dir / "grpo_summary.json").read_text())
    print(f"\n[FC-2 2-Chip GRPO + Robometer-4B] {json.dumps(summary, indent=2)}")
    assert summary["reward_source"] == "robometer"
    assert len(summary["iterations"]) == 1
    assert len(summary["iterations"][0]["group_rewards"]) == 2
    assert (out_dir / "pretrained_model" / "model.safetensors").is_file()
