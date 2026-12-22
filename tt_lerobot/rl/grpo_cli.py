"""Blackhole GRPO RL Post-Training CLI (``tt-lerobot-grpo``).

Supports closed-loop GRPO post-training on Tenstorrent Blackhole using either:
  - ``--reward_source sim``: native gym simulator rewards (e.g. PushT)
  - ``--reward_source robometer``: live **Blackhole ``Robometer-4B``** visual progress rewards
    running in an isolated worker process on ``--robometer_chip`` (e.g. Chip 1 while Chip 0
    runs Policy Rollout + Blackhole TTML GRPO updates — zero UMD collision, zero reload cost!).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

from tt_lerobot.rl.grpo_vla import VLAGRPOConfig, run_flow_or_diffusion_grpo_posttraining

REPO_ROOT = Path(__file__).resolve().parents[2]
TT_ENV_SCRIPT = REPO_ROOT / "scripts" / "tt_env.sh"


def _robometer_worker_main(model_id: str, max_frames: int) -> None:
    """Persistent single-chip Blackhole Robometer-4B reward scorer reading JSON requests on stdin."""
    import torch
    from lerobot.rewards import make_frame_scorer
    from lerobot.rewards.robometer.configuration_robometer import RobometerConfig
    from lerobot.rewards.robometer.modeling_robometer import RobometerRewardModel
    from tt_lerobot.rewards.robometer_ttnn import attach_tt_robometer

    cfg = RobometerConfig.from_pretrained(model_id)
    cfg.device = "cpu"
    cfg.image_key = "observation.image"
    cfg.num_subsampled_frames = int(max_frames)
    model = RobometerRewardModel.from_pretrained(model_id, config=cfg)
    model.to("cpu").eval()
    eng = attach_tt_robometer(model)
    scorer = make_frame_scorer(model, batch_size=1)
    print("ROBOMETER_READY", flush=True)
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            if req.get("cmd") == "quit":
                break
            frames_np = np.load(req["frames_path"])  # [T, H, W, 3] uint8
            if frames_np.shape[0] != max_frames:
                idx = np.linspace(0, frames_np.shape[0] - 1, max_frames).round().astype(int)
                frames_np = frames_np[idx]
            task = str(req.get("task") or "Push the T-shaped block onto the target outline")
            # Format frames [1, T, 3, H, W] float32 in [0, 1] -> Robometer preprocessor + predict_progress
            frames_chw = torch.from_numpy(frames_np).permute(0, 3, 1, 2).float() / 255.0
            with torch.inference_mode():
                encoded = scorer.preprocessor({cfg.image_key: frames_chw.unsqueeze(0), cfg.task_key: task})
                pred = model.predict_progress(encoded)
                score = float(pred.progress[0, -1].item())
            print("SCORE_JSON:" + json.dumps({"score": score}), flush=True)
    finally:
        eng.close()


class BlackholeRobometerRewardClient:
    """Manages an isolated Blackhole ``Robometer-4B`` worker on ``robometer_chip``."""

    def __init__(
        self,
        *,
        chip: int = 1,
        model_id: str = "lerobot/Robometer-4B",
        task: str = "Push the T-shaped block onto the target outline",
        max_frames: int = 8,
    ) -> None:
        self.chip = int(chip)
        self.model_id = model_id
        self.task = task
        self.max_frames = int(max_frames)
        self._tmpdir = tempfile.TemporaryDirectory(prefix="tt_grpo_rbm_")
        self._stderr_path = Path(self._tmpdir.name) / "robometer_worker_stderr.log"
        self._stderr_fh = None
        self._proc: Optional[subprocess.Popen] = None

    def start(self) -> None:
        cmd = (
            f"source {TT_ENV_SCRIPT} 1chip {self.chip} && "
            f"{sys.executable} -m tt_lerobot.rl.grpo_cli "
            f"--_robometer_worker --robometer_model {self.model_id!r} --robometer_max_frames {self.max_frames}"
        )
        self._stderr_fh = open(self._stderr_path, "w")
        self._proc = subprocess.Popen(
            ["bash", "-lc", cmd],
            cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_fh,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            if line.strip() == "ROBOMETER_READY":
                return
        self._stderr_fh.flush()
        stderr = self._stderr_path.read_text() if self._stderr_path.exists() else ""
        raise RuntimeError(f"Blackhole Robometer-4B worker on chip {self.chip} failed to start:\n{stderr[-2500:]}")

    def score_rollout(self, frames: List[np.ndarray], sim_fallback: float) -> float:
        if not frames or self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            return float(sim_fallback)
        arr = np.stack([np.asarray(f, dtype=np.uint8) for f in frames], axis=0)
        npy_path = Path(self._tmpdir.name) / "rollout.npy"
        np.save(npy_path, arr)
        self._proc.stdin.write(json.dumps({"frames_path": str(npy_path), "task": self.task}) + "\n")
        self._proc.stdin.flush()
        for line in self._proc.stdout:
            if line.startswith("SCORE_JSON:"):
                return float(json.loads(line[len("SCORE_JSON:") :])["score"])
        stderr = self._stderr_path.read_text() if self._stderr_path.exists() else ""
        raise RuntimeError(f"Robometer-4B worker terminated while scoring rollout:\n{stderr[-2000:]}")

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=15)
            except Exception:
                self._proc.kill()
            self._proc = None
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.close()
            except Exception:
                pass
            self._stderr_fh = None
        self._tmpdir.cleanup()


def main() -> None:
    p = argparse.ArgumentParser(description="Blackhole TTML GRPO RL post-training CLI")
    p.add_argument("--_robometer_worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--checkpoint_path", default=None, help="SFT ACTPolicy checkpoint directory")
    p.add_argument("--output_dir", default="outputs/tt_grpo")
    p.add_argument("--reward_source", choices=["sim", "robometer"], default="sim")
    p.add_argument("--robometer_chip", type=int, default=1, help="Isolated Blackhole chip for Robometer-4B worker")
    p.add_argument("--robometer_model", default="lerobot/Robometer-4B")
    p.add_argument("--robometer_max_frames", type=int, default=8)
    p.add_argument("--task", default="Push the T-shaped block onto the target outline")
    p.add_argument("--group_size", type=int, default=4)
    p.add_argument("--num_iterations", type=int, default=3)
    p.add_argument("--update_epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--action_std", type=float, default=0.08)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--kl_beta", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max_episode_steps", type=int, default=120)
    p.add_argument("--n_action_steps", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args._robometer_worker:
        _robometer_worker_main(args.robometer_model, args.robometer_max_frames)
        return

    if not args.checkpoint_path:
        p.error("--checkpoint_path is required")

    cfg = VLAGRPOConfig(
        group_size=args.group_size,
        num_iterations=args.num_iterations,
        update_epochs=args.update_epochs,
        batch_size=args.batch_size,
        action_std=args.action_std,
        clip_eps=args.clip_eps,
        kl_beta=args.kl_beta,
        lr=args.lr,
        max_episode_steps=args.max_episode_steps,
        n_action_steps=args.n_action_steps,
        seed=args.seed,
    )

    rbm_client: Optional[BlackholeRobometerRewardClient] = None
    reward_fn: Optional[Callable[[List[np.ndarray], float], float]] = None
    if args.reward_source == "robometer":
        rbm_client = BlackholeRobometerRewardClient(
            chip=args.robometer_chip,
            model_id=args.robometer_model,
            task=args.task,
            max_frames=args.robometer_max_frames,
        )
        rbm_client.start()
        reward_fn = rbm_client.score_rollout

    try:
        res = run_flow_or_diffusion_grpo_posttraining(
            args.checkpoint_path,
            cfg,
            reward_fn=reward_fn,
            output_dir=args.output_dir,
        )
        res["reward_source"] = args.reward_source
        out_p = Path(args.output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "grpo_summary.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
    finally:
        if rbm_client is not None:
            rbm_client.close()


if __name__ == "__main__":
    main()
