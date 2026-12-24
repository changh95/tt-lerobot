# SPDX-License-Identifier: Apache-2.0
"""Closed-loop MuJoCo LIBERO-Spatial evaluation & video demo for the LaWAM Blackhole megakernel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from tt_lerobot.megakernel.lawam import (
    DEFAULT_BUCKETS,
    DEFAULT_DEMO_WEIGHTS_REPO,
    DEFAULT_EMBODIMENT_ID,
    DEFAULT_NUM_STEPS,
    LaWAMMegakernelModel,
)
from tt_lerobot.megakernel.libero_demo import run_libero_spatial_closed_loop_demo


def main() -> None:
    p = argparse.ArgumentParser(description="Run closed-loop LIBERO-Spatial demo with LaWAM on Blackhole.")
    p.add_argument("--weights", type=str, default=DEFAULT_DEMO_WEIGHTS_REPO)
    p.add_argument("--output-dir", type=str, default="/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/lawam-base-p150/demo_stage")
    p.add_argument("--tasks", type=str, default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--episodes-per-task", type=int, default=2)
    p.add_argument("--n-action-steps", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=280)
    p.add_argument("--num-steps", type=int, default=DEFAULT_NUM_STEPS)
    p.add_argument("--embodiment-id", type=int, default=DEFAULT_EMBODIMENT_ID)
    p.add_argument("--record-tasks", type=str, default="0,3,5,7")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--dispatch", type=str, default=None)
    p.add_argument("--no-trace", action="store_true")
    p.add_argument("--bench-presets", action="store_true", help="Also benchmark all (bucket, N) presets and save JSON.")
    args = p.parse_args()

    task_ids = [int(x) for x in args.tasks.split(",") if x.strip()]
    record_ids = [int(x) for x in args.record_tasks.split(",") if x.strip()]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = LaWAMMegakernelModel(
        args.weights,
        dispatch=args.dispatch,
        buckets=DEFAULT_BUCKETS,
        default_num_steps=args.num_steps,
        default_embodiment_id=args.embodiment_id,
        use_trace=not args.no_trace,
    )
    try:
        # Warm up bucket 224 trace before timing closed-loop calls so call 0 isn't skewed by compile/capture
        z = np.zeros((256, 256, 3), dtype=np.uint8)
        for _ in range(2):
            model.predict_chunk(z, z, "pick up the black bowl and place it on the plate", num_steps=args.num_steps, seed=0)

        call_state: Dict[str, Any] = {"ep_idx": 0, "call_idx": 0, "device_ms": [], "e2e_ms": []}

        def reset_fn() -> None:
            call_state["ep_idx"] += 1
            call_state["call_idx"] = 0

        def predict_chunk_fn(obs: Dict[str, Any]) -> Tuple[np.ndarray, float]:
            seed = int(args.seed) * 1000 + call_state["ep_idx"] * 1000 + call_state["call_idx"]
            call_state["call_idx"] += 1
            res = model.predict_chunk(
                obs["agentview_rgb"],
                obs["wrist_rgb"],
                obs["instruction"],
                num_steps=args.num_steps,
                embodiment_id=args.embodiment_id,
                seed=seed,
                postprocess=True,
            )
            call_state["device_ms"].append(float(res["device_ms"]))
            call_state["e2e_ms"].append(float(res["e2e_ms"]))
            return res["actions"], res["e2e_ms"]

        backend_stamp = (
            f"ttnn.generic_op modular persistent megakernel (6 stages, 1 Metal trace/bucket, "
            f"grid={model.preset.grid_x}x{model.preset.grid_y}, N={args.num_steps}, digest={model.kernel_digest})"
        )
        manifest = run_libero_spatial_closed_loop_demo(
            model_slug="lawam",
            model_display="LaWAM",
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
        dev_arr = np.asarray(call_state["device_ms"], dtype=np.float64)
        e2e_arr = np.asarray(call_state["e2e_ms"], dtype=np.float64)
        if dev_arr.size:
            manifest["device_ms_median"] = round(float(np.median(dev_arr)), 2)
            manifest["device_ms_p10"] = round(float(np.percentile(dev_arr, 10)), 2)
            manifest["device_ms_p90"] = round(float(np.percentile(dev_arr, 90)), 2)
            manifest["e2e_ms_median"] = round(float(np.median(e2e_arr)), 2)
            manifest["e2e_ms_p10"] = round(float(np.percentile(e2e_arr, 10)), 2)
            manifest["e2e_ms_p90"] = round(float(np.percentile(e2e_arr, 90)), 2)
            manifest_path = out_dir / "manifest.json"
            if manifest_path.exists():
                manifest_path.write_text(json.dumps(manifest, indent=2))
        print(
            f"\n[SUMMARY] LIBERO-Spatial: {manifest['n_success']}/{manifest['n_episodes']} "
            f"({manifest['success_rate_pct']:.1f}%, CI95={manifest['wilson_ci95_pct']}) | "
            f"device_ms={manifest.get('device_ms_median', 0.0):.2f} "
            f"(p10={manifest.get('device_ms_p10', 0.0):.2f}, p90={manifest.get('device_ms_p90', 0.0):.2f}) | "
            f"e2e_ms={manifest.get('e2e_ms_median', manifest['infer_ms_median']):.2f} "
            f"(p10={manifest.get('e2e_ms_p10', manifest['infer_ms_p10']):.2f}, "
            f"p90={manifest.get('e2e_ms_p90', manifest['infer_ms_p90']):.2f}, calls={manifest['policy_calls_total']})",
            flush=True,
        )

        if args.bench_presets:
            presets = []
            for b in DEFAULT_BUCKETS:
                for ns in (1, 4, 10):
                    st = model.benchmark_preset(b, ns, warmup=3, iters=20)
                    presets.append(st)
                    print(
                        f"  [preset] bucket={b:3d} N={ns:2d}: median={st['median_ms']:.2f} ms "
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
