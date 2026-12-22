# SPDX-License-Identifier: Apache-2.0
"""Closed-loop MuJoCo LIBERO-Spatial evaluation, video demo & preset benchmarks for FastWAM on Blackhole."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from tt_lerobot.megakernel.fastwam import (
    DEFAULT_DEMO_WEIGHTS_REPO,
    DEFAULT_NUM_STEPS,
    DEFAULT_SIGMA_SHIFT,
    FastWAMMegakernelModel,
    N_ACTION_STEPS,
    PROPRIO_DIM,
)
from tt_lerobot.megakernel.libero_demo import run_libero_spatial_closed_loop_demo


def main() -> None:
    p = argparse.ArgumentParser(description="Run closed-loop LIBERO-Spatial demo with FastWAM on Blackhole.")
    p.add_argument("--weights", type=str, default=DEFAULT_DEMO_WEIGHTS_REPO)
    p.add_argument(
        "--output-dir",
        type=str,
        default="/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/fastwam-base-p150/demo_stage",
    )
    p.add_argument("--tasks", type=str, default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--episodes-per-task", type=int, default=2)
    p.add_argument("--n-action-steps", type=int, default=N_ACTION_STEPS)
    p.add_argument("--max-steps", type=int, default=280)
    p.add_argument("--num-steps", type=int, default=DEFAULT_NUM_STEPS)
    p.add_argument("--sigma-shift", type=float, default=DEFAULT_SIGMA_SHIFT)
    p.add_argument("--record-tasks", type=str, default="0,3,5,7")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--dispatch", type=str, default=None)
    p.add_argument("--no-trace", action="store_true")
    p.add_argument("--bench-presets", action="store_true", help="Benchmark N=1,4,10 Metal trace replay presets and save JSON.")
    args = p.parse_args()

    task_ids = [int(x) for x in args.tasks.split(",") if x.strip()]
    record_ids = [int(x) for x in args.record_tasks.split(",") if x.strip()]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = FastWAMMegakernelModel(
        args.weights,
        dispatch=args.dispatch,
        default_num_steps=args.num_steps,
        default_sigma_shift=args.sigma_shift,
        use_trace=not args.no_trace,
    )
    try:
        # Warm up default Metal trace + host UMT5 text encoder BEFORE timing closed-loop calls
        z = np.zeros((224, 224, 3), dtype=np.uint8)
        s0 = np.zeros((PROPRIO_DIM,), dtype=np.float32)
        for _ in range(2):
            model.predict_chunk(
                z,
                z,
                s0,
                "pick up the black bowl between the plate and the ramekin and place it on the plate",
                num_steps=args.num_steps,
                sigma_shift=args.sigma_shift,
                seed=0,
            )

        call_state = {"ep_idx": 0, "call_idx": 0}

        def reset_fn() -> None:
            call_state["ep_idx"] += 1
            call_state["call_idx"] = 0

        def predict_chunk_fn(obs: Dict[str, Any]) -> Tuple[np.ndarray, float]:
            seed = int(args.seed) * 1000 + call_state["ep_idx"] * 1000 + call_state["call_idx"]
            call_state["call_idx"] += 1
            res = model.predict_chunk(
                obs["agentview_rgb"],
                obs["wrist_rgb"],
                obs["state"],
                obs["instruction"],
                num_steps=args.num_steps,
                sigma_shift=args.sigma_shift,
                seed=seed,
                postprocess=True,
            )
            return res["actions"], res["device_ms"]

        backend_stamp = (
            f"ttnn.generic_op modular persistent megakernel (3 stages: VAE_ENC + VIDEO_PREFILL + ACTION_LOOP, "
            f"1 Metal trace/preset, grid={model.preset.grid_x}x{model.preset.grid_y}, "
            f"N={args.num_steps}, shift={args.sigma_shift:g}, digest={model.kernel_digest})"
        )
        manifest = run_libero_spatial_closed_loop_demo(
            model_slug="fastwam",
            model_display="FastWAM",
            weights_repo=args.weights,
            backend_stamp=backend_stamp,
            predict_chunk_fn=predict_chunk_fn,
            output_demo_dir=out_dir,
            task_ids=task_ids,
            episodes_per_task=args.episodes_per_task,
            n_action_steps=args.n_action_steps,
            max_steps=args.max_steps,
            record_task_ids=record_ids,
            seed=args.seed,
            fps=20,
            reset_fn=reset_fn,
        )
        print(
            f"\n[SUMMARY] LIBERO-Spatial: {manifest['n_success']}/{manifest['n_episodes']} "
            f"({manifest['success_rate_pct']:.1f}%, CI95={manifest['wilson_ci95_pct']}) | "
            f"median={manifest['infer_ms_median']:.2f} ms (p10={manifest['infer_ms_p10']:.2f}, "
            f"p90={manifest['infer_ms_p90']:.2f}, calls={manifest['policy_calls_total']})",
            flush=True,
        )

        if args.bench_presets:
            presets = []
            for ns in (1, 4, 10):
                st = model.benchmark_preset(ns, sigma_shift=args.sigma_shift, warmup=3, iters=20)
                presets.append(st)
                print(
                    f"  [preset] N={ns:2d} (shift={args.sigma_shift:g}): median={st['median_ms']:.2f} ms "
                    f"p10={st['p10_ms']:.2f} ms p90={st['p90_ms']:.2f} ms",
                    flush=True,
                )
            preset_path = out_dir.parent / "preset_latencies.json"
            preset_path.write_text(json.dumps(presets, indent=2))
            print(f"[presets] Saved {preset_path}", flush=True)
    finally:
        model.close()


if __name__ == "__main__":
    main()
