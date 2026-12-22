"""Blackhole 1-chip and 4-chip episode-parallel dataset scoring CLI (``tt-lerobot-score``).

Writes native LeRobot ``scores/<score_name>.parquet`` + ``scores/<score_name>_info.json``
files identical to unmodified ``lerobot-score``, while accelerating ``Robometer-4B`` and
zero-shot ``TOPReward`` across 1 or all 4 QuietBox 2 Blackhole chips!

Examples:
  # 1-chip Robometer-4B scoring on Chip 0:
  source scripts/tt_env.sh 1chip 0
  tt-lerobot-score --model_type robometer --model_path lerobot/Robometer-4B \\
      --repo_id lerobot/svla_so101_pickplace --image_key observation.images.up --episodes 0,1

  # 4-chip episode-parallel Robometer-4B scoring across Chips 0..3:
  tt-lerobot-score --model_type robometer --model_path lerobot/Robometer-4B \\
      --repo_id lerobot/svla_so101_pickplace --image_key observation.images.up \\
      --episodes 0,1,2,3 --num_chips 4
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from lerobot.datasets import LeRobotDataset, add_scores
from lerobot.rewards import make_frame_scorer, score_dataset
from lerobot.rewards.robometer.configuration_robometer import (
    ROBOMETER_PROGRESS_SIGNAL,
    ROBOMETER_SUCCESS_PROBABILITY_SIGNAL,
    RobometerConfig,
)
from lerobot.rewards.robometer.modeling_robometer import RobometerRewardModel
from lerobot.rewards.robometer.scoring_robometer import RobometerFrameScorer, _build_subsample_indices
from lerobot.rewards.scoring import FrameSignals, interpolate_progress
from lerobot.rewards.topreward.configuration_topreward import TOPRewardConfig
from lerobot.rewards.topreward.modeling_topreward import TOPRewardModel
from lerobot.rewards.topreward.processor_topreward import make_topreward_pre_post_processors
from lerobot.rewards.topreward.scoring_topreward import TOPRewardFrameScorer

from .qwen3_vl_prefill import Qwen3VLPrefillConfig
from .robometer_ttnn import attach_tt_robometer
from .topreward_ttnn import attach_tt_topreward

REPO_ROOT = Path(__file__).resolve().parents[2]


def _parse_episodes(spec: str | None) -> list[int] | None:
    if spec is None or spec.strip() == "":
        return None
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


class _SubsampledRobometerScorer(RobometerFrameScorer):
    """Optional K-sample interpolated Robometer scorer (mirrors TOPReward's ``num_samples``)."""

    def __init__(self, base: RobometerFrameScorer, num_samples: int) -> None:
        super().__init__(base.model, base.preprocessor, batch_size=base.batch_size)
        self.num_samples = num_samples

    def score_episode(self, dataset: LeRobotDataset, episode_index: int) -> FrameSignals:
        import torch

        config = self.model.config
        episode = dataset.meta.episodes[episode_index]
        episode_start = int(episode["dataset_from_index"])
        episode_end = int(episode["dataset_to_index"])
        num_frames = episode_end - episode_start
        if self.num_samples >= num_frames:
            return super().score_episode(dataset, episode_index)

        mapping = dataset.absolute_to_relative_idx
        positions = [
            index if mapping is None else mapping[index] for index in range(episode_start, episode_end)
        ]
        task = dataset[positions[0]].get(config.task_key)
        episode_frames = torch.stack([dataset[position][config.image_key] for position in positions])

        sample_idx = np.unique(np.linspace(0, num_frames - 1, self.num_samples).round().astype(np.int64))
        all_sub = _build_subsample_indices(num_frames, config.num_subsampled_frames)
        prog_s = np.empty(len(sample_idx), dtype=np.float64)
        succ_s = np.empty(len(sample_idx), dtype=np.float64)

        self.model.eval()
        with torch.inference_mode():
            for start in range(0, len(sample_idx), self.batch_size):
                end = min(start + self.batch_size, len(sample_idx))
                prefixes = torch.stack(
                    [episode_frames[all_sub[int(sample_idx[i])]] for i in range(start, end)]
                )
                encoded = self.preprocessor({config.image_key: prefixes, config.task_key: task})
                pred = self.model.predict_progress(encoded)
                prog_s[start:end] = pred.progress[:, -1].cpu().numpy()
                succ_s[start:end] = pred.success_probability[:, -1].cpu().numpy()

        all_x = np.arange(num_frames, dtype=np.int64)
        prog_full = interpolate_progress(sample_idx, prog_s, all_x).astype(np.float32)
        succ_full = interpolate_progress(sample_idx, succ_s, all_x).astype(np.float32)
        return FrameSignals(
            frame_indices=all_x,
            signals={
                ROBOMETER_PROGRESS_SIGNAL: prog_full,
                ROBOMETER_SUCCESS_PROBABILITY_SIGNAL: succ_full,
            },
        )


def _build_tt_scorer(args: argparse.Namespace):
    if args.model_type == "robometer":
        cfg = RobometerConfig.from_pretrained(args.model_path)
        cfg.device = "cpu"
        cfg.image_key = args.image_key
        if args.num_subsampled_frames is not None:
            cfg.num_subsampled_frames = args.num_subsampled_frames
        model = RobometerRewardModel.from_pretrained(args.model_path, config=cfg)
        engine = attach_tt_robometer(
            model,
            cfg=Qwen3VLPrefillConfig(
                base_model_id=model.config.base_model_id,
                cache_tag=f"robometer_4b_{args.precision}",
                precision=args.precision,
                dtype="bfloat16" if args.precision == "bf16" else "bfloat8_b",
                vision_dtype="bfloat16",
            ),
        )
        scorer = make_frame_scorer(model, batch_size=args.batch_size)
        if args.num_samples is not None and args.num_samples >= 2:
            scorer = _SubsampledRobometerScorer(scorer, args.num_samples)
        return scorer, engine
    elif args.model_type == "topreward":
        cfg = TOPRewardConfig(
            vlm_name=args.model_path,
            image_key=args.image_key,
            device="cpu",
            max_frames=args.num_subsampled_frames or 8,
            num_samples=args.num_samples or 15,
        )
        model = TOPRewardModel(cfg)
        model.eval()
        tr_prec = "bf16" if args.precision == "accuracy" else args.precision
        engine = attach_tt_topreward(
            model,
            cfg=Qwen3VLPrefillConfig(
                base_model_id=args.model_path,
                cache_tag=f"topreward_{tr_prec}_" + args.model_path.replace("/", "_").lower(),
                precision=tr_prec,
                dtype="bfloat16" if tr_prec == "bf16" else "bfloat8_b",
                vision_dtype="bfloat16",
            ),
        )
        # Preserve cfg.max_frames so long episodes stay within Blackhole 8K context
        pre, _ = make_topreward_pre_post_processors(cfg)
        scorer = TOPRewardFrameScorer(model, pre)
        return scorer, engine
    elif args.model_type == "sarm":
        import ttml
        from lerobot.rewards.sarm.configuration_sarm import SARMConfig
        from lerobot.rewards.sarm.modeling_sarm import SARMRewardModel
        from .sarm_ttml import attach_tt_sarm

        cfg = SARMConfig.from_pretrained(args.model_path)
        cfg.device = "cpu"
        model = SARMRewardModel.from_pretrained(args.model_path, config=cfg)
        model.eval()
        ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
        eng = attach_tt_sarm(model)

        class _CloseHandle:
            def close(self) -> None:
                ttml.close_device_mesh()

        scorer = make_frame_scorer(model, batch_size=args.batch_size)
        return scorer, _CloseHandle()
    else:
        raise ValueError(f"Unsupported model_type={args.model_type!r}")


def _run_worker(args: argparse.Namespace) -> None:
    """Single-chip worker: score assigned episodes and dump per-episode NPZ + provenance JSON."""
    episodes = _parse_episodes(args.episodes)
    assert episodes, "--worker_out requires non-empty --episodes"
    out_dir = Path(args.worker_out)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = LeRobotDataset(args.repo_id, root=args.root, episodes=episodes)
    scorer, engine = _build_tt_scorer(args)
    try:
        t0 = time.perf_counter()
        total_frames = 0
        for ep in episodes:
            t_ep = time.perf_counter()
            fs = scorer.score_episode(dataset, ep)
            total_frames += len(fs.frame_indices)
            payload = {"frame_indices": fs.frame_indices}
            for k, v in fs.signals.items():
                payload[f"sig__{k}"] = v
            np.savez(out_dir / f"ep_{ep}.npz", **payload)
            print(
                f"[chip={os.environ.get('TT_VISIBLE_DEVICES', '?')}] ep={ep} "
                f"frames={len(fs.frame_indices)} elapsed={time.perf_counter() - t_ep:.2f}s",
                flush=True,
            )
        elapsed = time.perf_counter() - t0
        meta = {
            "provenance": dict(scorer.provenance),
            "signals": {k: asdict(v) for k, v in scorer.descriptors.items()},
            "scorer_name": scorer.name,
            "total_frames": total_frames,
            "elapsed_s": elapsed,
        }
        (out_dir / f"meta_chip{os.environ.get('TT_VISIBLE_DEVICES', '0')}.json").write_text(
            json.dumps(meta, indent=2)
        )
    finally:
        engine.close()


def _run_multichip_coordinator(args: argparse.Namespace) -> None:
    """Spawn N isolated Blackhole chip workers (0..N-1) and merge into native LeRobot scores."""
    ds_meta = LeRobotDataset(args.repo_id, root=args.root, episodes=_parse_episodes(args.episodes))
    episodes = _parse_episodes(args.episodes)
    if episodes is None:
        episodes = list(range(ds_meta.meta.total_episodes))

    chip_ids = [int(c) for c in args.chip_ids.split(",")] if args.chip_ids else list(range(args.num_chips))
    shards: list[list[int]] = [[] for _ in chip_ids]
    for i, ep in enumerate(episodes):
        shards[i % len(chip_ids)].append(ep)

    with tempfile.TemporaryDirectory(prefix="tt_lerobot_score_mc_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        procs: list[tuple[int, subprocess.Popen]] = []
        t0 = time.perf_counter()
        for chip, ep_shard in zip(chip_ids, shards):
            if not ep_shard:
                continue
            ep_str = ",".join(str(e) for e in ep_shard)
            worker_args = [
                f"--model_type={args.model_type}",
                f"--model_path={args.model_path}",
                f"--repo_id={args.repo_id}",
                f"--image_key={args.image_key}",
                f"--episodes={ep_str}",
                f"--batch_size={args.batch_size}",
                f"--precision={args.precision}",
                f"--worker_out={tmp_path}",
            ]
            if args.num_samples is not None:
                worker_args.append(f"--num_samples={args.num_samples}")
            if args.root is not None:
                worker_args.append(f"--root={args.root}")
            if args.num_subsampled_frames is not None:
                worker_args.append(f"--num_subsampled_frames={args.num_subsampled_frames}")
            cmd = (
                f"export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 && "
                f"source {REPO_ROOT}/scripts/tt_env.sh 1chip {chip} && "
                f"source {REPO_ROOT}/.venv/bin/activate && "
                f"exec python -m tt_lerobot.rewards.score_cli {' '.join(worker_args)}"
            )
            p = subprocess.Popen(["bash", "-lc", cmd], cwd=str(REPO_ROOT))
            procs.append((chip, p))

        failed = []
        for chip, p in procs:
            rc = p.wait()
            if rc != 0:
                failed.append((chip, rc))
        if failed:
            raise RuntimeError(f"Multi-chip score workers failed: {failed}")

        wall_s = time.perf_counter() - t0
        meta_files = sorted(tmp_path.glob("meta_chip*.json"))
        first_meta = json.loads(meta_files[0].read_text())
        score_name = args.score_name or first_meta["scorer_name"]
        info = {
            "provenance": first_meta["provenance"],
            "signals": first_meta["signals"],
        }

        def _load_episode(ep_idx: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
            data = np.load(tmp_path / f"ep_{ep_idx}.npz")
            frame_indices = data["frame_indices"]
            signals = {k[len("sig__") :]: data[k] for k in data.files if k.startswith("sig__")}
            return frame_indices, signals

        add_scores(
            ds_meta,
            score_name,
            _load_episode,
            info=info,
            episodes=episodes,
            resume=False,
            overwrite=args.overwrite,
        )
        total_frames = sum(json.loads(mf.read_text())["total_frames"] for mf in meta_files)
        max_worker_compute_s = max(json.loads(mf.read_text())["elapsed_s"] for mf in meta_files)
        print(
            f"[tt-lerobot-score {len(procs)}-chip] DONE score={score_name!r} "
            f"episodes={len(episodes)} frames={total_frames} wall={wall_s:.2f}s "
            f"compute={max_worker_compute_s:.2f}s ({total_frames / max(max_worker_compute_s, 1e-6):.2f} frames/s)",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Blackhole 1-chip / 4-chip LeRobot reward dataset scorer")
    parser.add_argument("--model_type", choices=["robometer", "topreward", "sarm"], default="robometer")
    parser.add_argument("--model_path", default="lerobot/Robometer-4B")
    parser.add_argument("--repo_id", required=True)
    parser.add_argument("--root", default=None)
    parser.add_argument("--image_key", default="observation.images.up")
    parser.add_argument("--score_name", default=None)
    parser.add_argument("--episodes", default=None, help="Comma list or ranges, e.g. 0,1,2,3 or 0-7")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_subsampled_frames", type=int, default=None)
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Optional number of evenly-spaced prefixes per episode to score & interpolate (default: all frames for Robometer, 15 for TOPReward)",
    )
    parser.add_argument("--precision", choices=["bf16", "accuracy", "performance"], default="accuracy")
    parser.add_argument("--num_chips", type=int, default=1)
    parser.add_argument("--chip_ids", default=None, help="Optional explicit chip list, e.g. 0,1,2,3")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--worker_out", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_out is not None:
        _run_worker(args)
        return

    if args.num_chips > 1:
        _run_multichip_coordinator(args)
        return

    episodes = _parse_episodes(args.episodes)
    dataset = LeRobotDataset(args.repo_id, root=args.root, episodes=episodes)
    scorer, engine = _build_tt_scorer(args)
    try:
        t0 = time.perf_counter()
        score_dataset(
            dataset,
            scorer,
            name=args.score_name or scorer.name,
            episodes=episodes,
            resume=False,
            overwrite=args.overwrite,
        )
        print(
            f"[tt-lerobot-score 1-chip] DONE score={(args.score_name or scorer.name)!r} "
            f"elapsed={time.perf_counter() - t0:.2f}s",
            flush=True,
        )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
