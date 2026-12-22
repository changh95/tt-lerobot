# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark, LIBERO-Spatial closed-loop demo, and Hugging Face publisher for ``changh95/evo1-base-p150``."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ..hf_package import HFPackageSpec, build_and_upload_hf_package
from ..libero_demo import run_libero_spatial_closed_loop_demo
from .model import Evo1Megakernel


def run_benchmark_and_demo(
    *,
    weights_repo: str = "zuoxingdong/evo1_libero",
    base_weights_repo: str = "zuoxingdong/evo1_libero",
    hf_repo: str = "changh95/evo1-base-p150",
    stage_dir: str = "/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/evo1-base-p150",
    device_id: int = 0,
    num_steps: int = 32,
    n_action_steps: int = 14,
    max_steps: int = 280,
    episodes_per_task: int = 2,
    task_ids: Sequence[int] = tuple(range(10)),
    record_task_ids: Sequence[int] = (0, 3, 5, 7),
    prompt_buckets: Sequence[int] = (64, 128, 224),
    step_counts: Sequence[int] = (10, 16, 32),
    binarize_gripper: bool = True,
    push: bool = True,
) -> Dict[str, Any]:
    stage_root = Path(stage_dir)
    demo_dir = Path("/tmp/evo1_demo_staging_chip0")
    if demo_dir.exists():
        shutil.rmtree(demo_dir)
    demo_dir.mkdir(parents=True, exist_ok=True)

    with Evo1Megakernel(
        weights_repo,
        device_id=device_id,
        num_cameras=2,
        num_steps=num_steps,
        prompt_buckets=prompt_buckets,
    ) as model:
        digest = model.kernel_digest
        print(f"[evo1] Kernel digest: {digest}", flush=True)
        print(
            f"[evo1] Benchmarking Metal trace replay across buckets={list(prompt_buckets)} x steps={list(step_counts)}...",
            flush=True,
        )
        preset_latencies = model.benchmark_preset_replay(
            prompt_buckets=prompt_buckets,
            step_counts=step_counts,
            n_warmup=3,
            n_iters=25,
        )
        for name, med, p10, p90 in preset_latencies:
            print(f"  preset {name:18s}: median={med:6.2f} ms  p10={p10:6.2f} ms  p90={p90:6.2f} ms", flush=True)

        # Deterministic per-episode, per-call RNG matching LeRobot EVO-1 uniform [-1, 1) noise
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
                num_steps=num_steps,
                binarize_gripper=binarize_gripper,
            )
            return chunk, lat_ms

        print(
            f"[evo1] Running LIBERO-Spatial closed-loop demo "
            f"({len(task_ids)} tasks x {episodes_per_task} eps, N={num_steps}, n_action_steps={n_action_steps})...",
            flush=True,
        )
        manifest = run_libero_spatial_closed_loop_demo(
            model_slug="evo1",
            model_display="EVO-1",
            weights_repo=weights_repo,
            backend_stamp=f"ttnn.generic_op modular persistent megakernel ({digest}, Metal trace, N={num_steps})",
            predict_chunk_fn=predict_chunk_fn,
            output_demo_dir=demo_dir,
            task_ids=task_ids,
            episodes_per_task=episodes_per_task,
            n_action_steps=n_action_steps,
            max_steps=max_steps,
            record_task_ids=record_task_ids,
            reset_fn=reset_fn,
        )

    pkg_root = Path(__file__).resolve().parent
    mk_root = pkg_root.parent
    code_sources: List[Tuple[Path, str]] = [
        (pkg_root / "server" / "app.py", "server/app.py"),
        (mk_root.parent / "__init__.py", "tt_lerobot/__init__.py"),
        (mk_root / "__init__.py", "tt_lerobot/megakernel/__init__.py"),
        (mk_root / "common.py", "tt_lerobot/megakernel/common.py"),
        (mk_root / "libero_demo.py", "tt_lerobot/megakernel/libero_demo.py"),
        (pkg_root, "tt_lerobot/megakernel/evo1"),
    ]

    spec = HFPackageSpec(
        hf_repo=hf_repo,
        model_name="evo1-base-p150",
        model_display="EVO-1",
        model_family_tag="vla",
        base_weights_repo=base_weights_repo,
        demo_weights_repo=weights_repo,
        license_name="other",
        paper_arxiv="2511.04555",
        stages_summary=[
            (
                "Stage 1 (`EVO_VISION`, `ttnn.generic_op`)",
                "24-layer InternViT-300M (`448x448`, 1025 tokens = 1024 patches + CLS, LayerScale folded) "
                "+ 2x2 pixel-shuffle (`256 x 4096`) + InternVLMultiModalProjector (`4096 -> 896 -> GELU -> 896`).",
            ),
            (
                "Stage 2 (`EVO_PREFIX`, `ttnn.generic_op`)",
                "Hybrid Vision+Token embed + 14-layer Qwen2.5-0.5B (`hidden=896`, GQA 7:1, QKV bias, "
                "dynamic RoPE `theta=1e6`, SwiGLU) + final `language_model.norm` with bit-exact absent-view compaction.",
            ),
            (
                "Stage 3 (`EVO_EXPERT`, `ttnn.generic_op`)",
                "State MLP (`24 -> 1024 -> 896`) + one-time 8-layer bfp8 Cross-Attn K/V precompute + "
                "runtime `N` Euler steps (`1..32`, zero trace recapture) of ActionEncoder + 8-layer DiT cross-attention "
                "blocks (`hidden=896`, 8 heads, `head_dim=112 -> 128`, folded LN1/LN2+time/norm_out) + "
                "`seq_pool_proj` (`44800 -> 896`) + `mlp_head`, all 3 stages captured in one Metal trace per prompt bucket.",
            ),
        ],
        compiled_params=[
            ("worker_grid", "PI05_DISPATCH / TT_MK_DISPATCH", "11x10 (tensix) or 12x10 (eth)", "11x10"),
            ("num_cameras", "num_cameras", "1..3 (448x448 InternVL3 bicubic RGB)", "2"),
            ("prompt_bucket", "prompt_buckets", "{64, 128, 224} non-image tokens", "64/128/224"),
            ("action_row_bucket", "action_row_bucket", "64 (chunk_size=50)", "64"),
            ("math_fidelity", "mm_fidelity / att_fidelity", "HiFi2 / HiFi3", "HiFi3"),
        ],
        runtime_params=[
            ("num_steps", "POST /predict.num_steps", "1..32 Euler steps (read inside trace, zero recapture)", "32"),
            ("dt", "computed as +1.0 / num_steps", "[0.03125, 1.0] (NOISE_AT_ZERO)", "+0.03125"),
            ("prompt_bucket", "POST /predict.prompt_bucket", "auto (smallest bucket >= non-img tokens) or explicit", "auto"),
            ("images", "POST /predict.images", "num_cameras x base64 RGB (auto-resized 448x448)", "2 cameras"),
            ("prompt", "POST /predict.prompt", "UTF-8 instruction (InternVL3 compacted template)", "required"),
            ("state", "POST /predict.state", "8D robot state (MIN_MAX normalized + padded to 24)", "required"),
            ("seed", "POST /predict.seed", "optional int RNG seed for uniform [-1, 1) noise", "None"),
        ],
        preset_latencies=preset_latencies,
        kernel_digest=digest,
        demo_manifest=manifest,
        code_sources=code_sources,
        demo_dir=demo_dir,
        extra_tags=("evo1", "internvl3", "qwen2", "flow-matching", "dit", "libero"),
    )

    out_path = build_and_upload_hf_package(spec, stage_root, push=push)
    init_f = out_path / "code" / "tt_lerobot" / "__init__.py"
    if not init_f.exists():
        init_f.write_text('"""Standalone tt_lerobot namespace for evo1-base-p150."""\n')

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
    ap.add_argument("--weights", default="zuoxingdong/evo1_libero")
    ap.add_argument("--base-weights", default="zuoxingdong/evo1_libero")
    ap.add_argument("--hf-repo", default="changh95/evo1-base-p150")
    ap.add_argument("--stage-dir", default="/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/evo1-base-p150")
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--num-steps", type=int, default=32)
    ap.add_argument("--n-action-steps", type=int, default=14)
    ap.add_argument("--max-steps", type=int, default=280)
    ap.add_argument("--episodes-per-task", type=int, default=2)
    ap.add_argument("--no-binarize-gripper", action="store_true")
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
        binarize_gripper=not args.no_binarize_gripper,
        push=not args.no_push,
    )


if __name__ == "__main__":
    main()
