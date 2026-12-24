# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark, LIBERO-Spatial closed-loop demo, and Hugging Face publisher for ``changh95/pi0-base-p150``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..hf_package import HFPackageSpec, build_and_upload_hf_package
from ..libero_demo import run_libero_spatial_closed_loop_demo
from .model import PI0Megakernel


def run_benchmark_and_demo(
    *,
    weights_repo: str = "lerobot/pi0_libero_finetuned_v044",
    base_weights_repo: str = "lerobot/pi0_base",
    hf_repo: str = "changh95/pi0-base-p150",
    stage_dir: str = "/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/pi0-base-p150",
    device_id: int = 0,
    num_steps: int = 10,
    n_action_steps: int = 8,
    max_steps: int = 280,
    episodes_per_task: int = 2,
    task_ids: Sequence[int] = tuple(range(10)),
    record_task_ids: Sequence[int] = (0, 3, 5, 7),
    bench_s32: bool = True,
    push: bool = True,
) -> Dict[str, Any]:
    stage_root = Path(stage_dir)
    demo_dir = Path("/tmp/pi0_demo_staging_chip0")
    if demo_dir.exists():
        import shutil

        shutil.rmtree(demo_dir)
    demo_dir.mkdir(parents=True, exist_ok=True)

    preset_latencies: List[Tuple[str, float, float, float]] = []

    # 1. Measure c2_s64 presets + run full LIBERO-Spatial closed-loop demo (H=50 -> S=64)
    with PI0Megakernel(
        weights_repo,
        device_id=device_id,
        num_cameras=2,
        action_horizon=50,
        num_steps=num_steps,
    ) as model:
        digest = model.kernel_digest
        print(f"[pi0] Kernel digest: {digest}", flush=True)
        print("[pi0] Benchmarking c2_l{32,64,128,224}_s64 Metal trace replay...", flush=True)
        lats_s64 = model.benchmark_preset_replay((32, 64, 128, 224), n_warmup=3, n_iters=25)
        for name, med, p10, p90 in lats_s64:
            print(f"  preset {name:14s}: median={med:6.2f} ms  p10={p10:6.2f} ms  p90={p90:6.2f} ms", flush=True)
        preset_latencies.extend(lats_s64)

        # Deterministic per-episode, per-call RNG matching LeRobot PI0Policy.select_action() fresh noise
        ep_rng = {"ep": 0, "call": 0}

        def reset_fn() -> None:
            ep_rng["ep"] += 1
            ep_rng["call"] = 0

        def predict_chunk_fn(obs: Dict[str, Any]) -> Tuple[np.ndarray, float]:
            ep_rng["call"] += 1
            chunk, lat_ms, _ = model.predict(
                [obs["agentview_rgb"], obs["wrist_rgb"]],
                obs["instruction"],
                obs["state"],
                seed=1000 + ep_rng["ep"] * 1000 + ep_rng["call"],
            )
            return chunk, lat_ms

        print(f"[pi0] Running LIBERO-Spatial closed-loop demo ({len(task_ids)} tasks x {episodes_per_task} eps)...", flush=True)
        manifest = run_libero_spatial_closed_loop_demo(
            model_slug="pi0",
            model_display="Pi-0",
            weights_repo=weights_repo,
            backend_stamp=f"ttnn.generic_op modular persistent megakernel ({digest}, Metal trace)",
            predict_chunk_fn=predict_chunk_fn,
            output_demo_dir=demo_dir,
            task_ids=task_ids,
            episodes_per_task=episodes_per_task,
            n_action_steps=n_action_steps,
            max_steps=max_steps,
            record_task_ids=record_task_ids,
            reset_fn=reset_fn,
        )

    # 2. Optionally measure c2_s32 presets (action_horizon <= 31 -> suffix bucket S=32)
    if bench_s32:
        with PI0Megakernel(
            weights_repo,
            device_id=device_id,
            num_cameras=2,
            action_horizon=30,
            num_steps=num_steps,
        ) as model32:
            print("[pi0] Benchmarking c2_l{32,64,128,224}_s32 Metal trace replay...", flush=True)
            lats_s32 = model32.benchmark_preset_replay((32, 64, 128, 224), n_warmup=3, n_iters=25)
            for name, med, p10, p90 in lats_s32:
                print(f"  preset {name:14s}: median={med:6.2f} ms  p10={p10:6.2f} ms  p90={p90:6.2f} ms", flush=True)
            preset_latencies.extend(lats_s32)

    # 3. Package & publish to Hugging Face
    pkg_root = Path(__file__).resolve().parent
    mk_root = pkg_root.parent
    code_sources: List[Tuple[Path, str]] = [
        (pkg_root / "server" / "app.py", "server/app.py"),
        (mk_root.parent / "__init__.py", "tt_lerobot/__init__.py"),
        (mk_root / "__init__.py", "tt_lerobot/megakernel/__init__.py"),
        (mk_root / "common.py", "tt_lerobot/megakernel/common.py"),
        (mk_root / "libero_demo.py", "tt_lerobot/megakernel/libero_demo.py"),
        (pkg_root, "tt_lerobot/megakernel/pi0"),
    ]

    spec = HFPackageSpec(
        hf_repo=hf_repo,
        model_name="pi0-base-p150",
        model_display="Pi-0",
        model_family_tag="vla",
        base_weights_repo=base_weights_repo,
        demo_weights_repo=weights_repo,
        license_name="gemma",
        paper_arxiv="2410.24164",
        stages_summary=[
            (
                "Stage 1 (`VISION`, `ttnn.generic_op`)",
                "27-layer SigLIP-SO400M + multimodal linear projector (`1152 -> 2048`), `ROW_MOP` + `k_steps`, depth-4 `trid` weight feeder, 2-row batched FlashAttn, `bfp8` intermediates (`5.74 ms`).",
            ),
            (
                "Stage 2 (`PREFIX`, `ttnn.generic_op`)",
                "18-layer PaliGemma-2B bidirectional prefill (`ROW_MOP` + `k_steps`, grouped `W_VDOWN`, 1-pass `W_VATTN`) writing 18 `bfp8` K/V caches into permanent L1 (`12.01 ms`).",
            ),
            (
                "Stage 3 (`PI0_EXPERT`, `ttnn.generic_op`)",
                "18-layer Gemma-300M flow-matching denoiser (`330–360 GB/s` sustained BW, `9.22–10.06 ms` @ `N=10`): distributed `W_at2` across Owner cores, hoisted step-invariant `state_proj`, `bfp8` `o_proj`/`down`, Horner GELU, and 64B DRAM `ctrl_buf` for zero-recapture runtime Euler steps (`1..16`), all 3 stages captured in one Metal trace per prompt bucket.",
            ),
        ],
        compiled_params=[
            ("worker_grid", "PI05_DISPATCH / TT_MK_DISPATCH", "11x10 (tensix) or 12x10 (eth)", "11x10"),
            ("num_cameras", "num_cameras", "1..4 (224x224 RGB)", "2"),
            ("prompt_bucket", "prompt_buckets", "{32, 64, 128, 224} tokens", "32/64/128/224"),
            ("action_row_bucket", "suffix_rows = ceil32(1 + H)", "32 (H<=31) or 64 (H<=63)", "64 (H=50)"),
            ("math_fidelity", "PE_MM_FID / PE_ATT_FID / MK_FID", "HiFi3 vision/attn/expert, HiFi2 VLM", "HiFi3"),
        ],
        runtime_params=[
            ("num_steps", "POST /predict.num_steps", "1..16 Euler steps (updates H0 time bias in place)", "10"),
            ("dt", "computed as -1.0 / num_steps", "[-1.0, -0.0625]", "-0.1"),
            ("prompt_bucket", "POST /predict.prompt_bucket", "auto (smallest bucket >= n_tokens) or explicit", "auto"),
            ("images", "POST /predict.images", "num_cameras x base64 RGB (auto-resized 224x224)", "2 cameras"),
            ("prompt", "POST /predict.prompt", "UTF-8 instruction (PaliGemma right-padded)", "required"),
            ("state", "POST /predict.state", "8D robot state (MEAN_STD normalized + padded to 32)", "required"),
            ("seed", "POST /predict.seed", "optional int RNG seed for initial flow noise", "None"),
        ],
        preset_latencies=preset_latencies,
        kernel_digest=digest,
        demo_manifest=manifest,
        code_sources=code_sources,
        demo_dir=demo_dir,
        extra_tags=("pi0", "paligemma", "siglip", "gemma", "libero"),
    )

    out_path = build_and_upload_hf_package(spec, stage_root, push=push)
    # Ensure tt_lerobot/__init__.py exists in staged code/ for standalone imports
    init_f = out_path / "code" / "tt_lerobot" / "__init__.py"
    if not init_f.exists():
        init_f.write_text('"""Standalone tt_lerobot namespace for pi0-base-p150."""\n')

    summary = {
        "hf_repo": f"https://huggingface.co/{hf_repo}",
        "kernel_digest": digest,
        "preset_latencies": preset_latencies,
        "demo_manifest": {k: v for k, v in manifest.items() if k != "episodes"},
        "stage_dir": str(out_path),
    }
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="lerobot/pi0_libero_finetuned_v044")
    ap.add_argument("--base-weights", default="lerobot/pi0_base")
    ap.add_argument("--hf-repo", default="changh95/pi0-base-p150")
    ap.add_argument("--stage-dir", default="/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/pi0-base-p150")
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--num-steps", type=int, default=10)
    ap.add_argument("--n-action-steps", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=280)
    ap.add_argument("--episodes-per-task", type=int, default=2)
    ap.add_argument("--no-s32", action="store_true")
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args()

    run_benchmark_and_demo(
        weights_repo=args.weights,
        base_weights_repo=args.base_weights,
        hf_repo=args.hf_repo,
        stage_dir=args.stage_dir,
        device_id=args.device_id,
        num_steps=args.num_steps,
        n_action_steps=args.n_action_steps,
        max_steps=args.max_steps,
        episodes_per_task=args.episodes_per_task,
        bench_s32=not args.no_s32,
        push=not args.no_push,
    )


if __name__ == "__main__":
    main()
