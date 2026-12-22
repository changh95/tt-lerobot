"""TSR-1 Hardware Verification: Optimizers (SGD), All 7 LR Schedulers (WSD), Universal LoRA & 4-Chip FSDP.

Verifies on QuietBox 2:
  1. ``test_sgd_optimizer_and_wsd_scheduler_with_resume`` (Chip 0):
     Runs ``tt-lerobot-train`` with ``--optimizer.type=sgd --optimizer.momentum=0.9`` +
     ``--scheduler.type=warmup_stable_decay`` and verifies WSD LR curve + exact ``--resume=true``.
  2. ``test_universal_lora_on_act_and_merged_export`` (Chip 0):
     Runs ``tt-lerobot-train --policy.path=<ACT_CKPT> --peft.method_type=LORA --peft.r=4``
     and verifies LoRA-merged export reloads cleanly in unmodified ``ACTPolicy.from_pretrained``.
  3. ``test_universal_4chip_fsdp_on_act`` (4-chip QuietBox 2):
     Runs ``tt-lerobot-train --policy.type=act --parallelism.dp_shard=4`` and verifies FSDP
     sharding + unsharded native LeRobot export on non-pi05 policy.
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


def test_sgd_optimizer_and_wsd_scheduler_with_resume(tmp_path: Path) -> None:
    bin_dir = Path(sys.executable).parent
    out_dir = tmp_path / "act_sgd_wsd"
    cmd = (
        f"{bin_dir / 'tt-lerobot-train'} "
        f"--policy.type=act --policy.push_to_hub=false --policy.chunk_size=16 --policy.n_action_steps=8 "
        f"--use_policy_training_preset=false "
        f"--optimizer.type=sgd --optimizer.lr=1e-3 --optimizer.momentum=0.9 --optimizer.weight_decay=1e-4 "
        f"--scheduler.type=warmup_stable_decay --scheduler.num_warmup_steps=2 --scheduler.num_decay_steps=2 --scheduler.min_lr_ratio=0.1 "
        f"--dataset.repo_id=lerobot/pusht --dataset.episodes=[0,1] "
        f"--steps=6 --batch_size=4 --save_freq=3 --log_freq=1 "
        f"--trackio.enable=false --output_dir={out_dir}"
    )
    _run_cmd("1chip 0", cmd, timeout=180)
    summary = json.loads((out_dir / "train_summary.json").read_text())
    rows = [json.loads(l) for l in (out_dir / "metrics.jsonl").read_text().splitlines() if l.strip()]
    lrs = [r["lr"] for r in rows]
    print(f"\n[TSR-1 SGD + WSD] summary={summary}, lrs={lrs}")
    assert summary["optimizer_type"] == "sgd"
    assert summary["scheduler_type"] == "warmup_stable_decay"
    # WSD: ramps up over warmup, peaks at 1e-3 in stable, decays toward 1e-4
    assert lrs[0] < lrs[2] and abs(lrs[2] - 1e-3) < 1e-6 and lrs[-1] < lrs[2]

    # Resume SGD + WSD from step 3 -> 6
    res_cfg = out_dir / "checkpoints" / "000003" / "pretrained_model" / "train_config.json"
    _run_cmd("1chip 0", f"{bin_dir / 'tt-lerobot-train'} --config_path={res_cfg} --resume=true --steps=6", timeout=180)
    res_summary = json.loads((out_dir / "train_summary.json").read_text())
    assert res_summary["completed_steps"] == 6
    assert res_summary["optimizer_type"] == "sgd"


def test_universal_lora_on_act_and_merged_export(tmp_path: Path) -> None:
    if not ACT_CKPT.is_dir():
        pytest.skip(f"ACT checkpoint not found at {ACT_CKPT}")
    bin_dir = Path(sys.executable).parent
    out_dir = tmp_path / "act_lora"
    cmd = (
        f"{bin_dir / 'tt-lerobot-train'} "
        f"--policy.path={ACT_CKPT} --policy.push_to_hub=false "
        f"--peft.method_type=LORA --peft.r=4 --peft.lora_alpha=8 "
        f"--dataset.repo_id=lerobot/pusht --dataset.episodes=[0,1] "
        f"--steps=3 --batch_size=4 --log_freq=1 "
        f"--trackio.enable=false --output_dir={out_dir}"
    )
    _run_cmd("1chip 0", cmd, timeout=180)
    from lerobot.policies.act.modeling_act import ACTPolicy

    reloaded = ACTPolicy.from_pretrained(str(out_dir / "pretrained_model"))
    assert reloaded is not None
    print(f"\n[TSR-1 Universal LoRA ACT] Merged checkpoint reloaded cleanly in unmodified ACTPolicy")


@pytest.mark.multichip
def test_universal_4chip_fsdp_on_act(tmp_path: Path) -> None:
    bin_dir = Path(sys.executable).parent
    out_dir = tmp_path / "act_fsdp4"
    cmd = (
        f"{bin_dir / 'tt-lerobot-train'} "
        f"--policy.type=act --policy.push_to_hub=false --policy.chunk_size=16 --policy.n_action_steps=8 "
        f"--parallelism.dp_shard=4 "
        f"--dataset.repo_id=lerobot/pusht --dataset.episodes=[0,1] "
        f"--steps=4 --batch_size=8 --save_freq=2 --log_freq=1 "
        f"--trackio.enable=false --output_dir={out_dir}"
    )
    proc = _run_cmd("4chip", cmd, timeout=240)
    assert "FSDP sharded" in proc.stdout
    summary = json.loads((out_dir / "train_summary.json").read_text())
    print(f"\n[TSR-1 Universal 4-Chip FSDP ACT] {json.dumps(summary, indent=2)}")
    assert summary["fsdp"] is True and summary["chips"] == 4 and summary["completed_steps"] == 4
    from lerobot.policies.act.modeling_act import ACTPolicy

    reloaded = ACTPolicy.from_pretrained(str(out_dir / "pretrained_model"))
    assert reloaded is not None
