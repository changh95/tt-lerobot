# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark, LIBERO-Spatial closed-loop demo, and Hugging Face publisher for ``changh95/molmoact2-base-p150``."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ..hf_package import HFPackageSpec, build_and_upload_hf_package
from ..libero_demo import run_libero_spatial_closed_loop_demo
from .model import MolmoAct2Megakernel


def run_benchmark_and_demo(
    *,
    weights_repo: str = "allenai/MolmoAct2-LIBERO-LeRobot",
    base_weights_repo: str = "allenai/MolmoAct2",
    hf_repo: str = "changh95/molmoact2-base-p150",
    stage_dir: str = "/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/molmoact2-base-p150",
    device_id: int = 0,
    num_steps: int = 8,
    n_action_steps: int = 10,
    max_steps: int = 280,
    episodes_per_task: int = 2,
    task_ids: Sequence[int] = tuple(range(10)),
    record_task_ids: Sequence[int] = (0, 3, 5, 7),
    prompt_buckets: Sequence[int] = (512, 576, 640),
    step_counts: Sequence[int] = (1, 4, 8, 10),
    mm_fidelity: int = 2,
    att_fidelity: int = 2,
    push: bool = True,
) -> Dict[str, Any]:
    stage_root = Path(stage_dir)
    demo_dir = Path("/tmp/molmoact2_demo_staging_chip0")
    if demo_dir.exists():
        shutil.rmtree(demo_dir)
    demo_dir.mkdir(parents=True, exist_ok=True)

    with MolmoAct2Megakernel(
        weights_repo,
        device_id=device_id,
        num_cameras=2,
        num_steps=num_steps,
        prompt_buckets=prompt_buckets,
        mm_fidelity=mm_fidelity,
        att_fidelity=att_fidelity,
    ) as model:
        digest = model.kernel_digest
        print(f"[molmoact2] Kernel digest: {digest}", flush=True)
        print(
            f"[molmoact2] Benchmarking Metal trace replay across buckets={list(prompt_buckets)} x steps={list(step_counts)}...",
            flush=True,
        )
        preset_latencies = model.benchmark_preset_replay(
            prompt_buckets=prompt_buckets,
            step_counts=step_counts,
            n_warmup=3,
            n_iters=20,
        )
        for name, med, p10, p90 in preset_latencies:
            print(f"  preset {name:18s}: median={med:6.2f} ms  p10={p10:6.2f} ms  p90={p90:6.2f} ms", flush=True)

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
            )
            return chunk, lat_ms

        print(
            f"[molmoact2] Running LIBERO-Spatial closed-loop demo "
            f"({len(task_ids)} tasks x {episodes_per_task} eps, N={num_steps}, n_action_steps={n_action_steps})...",
            flush=True,
        )
        manifest = run_libero_spatial_closed_loop_demo(
            model_slug="molmoact2",
            model_display="MolmoAct2",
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
        (pkg_root, "tt_lerobot/megakernel/molmoact2"),
    ]

    spec = HFPackageSpec(
        hf_repo=hf_repo,
        model_name="molmoact2-base-p150",
        model_display="MolmoAct2",
        model_family_tag="vla",
        base_weights_repo=base_weights_repo,
        demo_weights_repo=weights_repo,
        license_name="apache-2.0",
        paper_arxiv="2508.07917",
        stages_summary=[
            (
                "Stage 1 (`MOLMO_VISION`, `ttnn.generic_op`)",
                "25-layer SigLIP-1152 (`378x378`, `27x27=729` patches padded to 768, fusing layers 24 & 18) "
                "+ 2x2 masked attention pooling (`196` tokens/cam, `16` heads, fp32 softmax) "
                "+ SwiGLU projector (`1152 -> 9728 -> 2560`, folding `wte[image_patch_id]` as output bias).",
            ),
            (
                "Stage 2 (`MOLMO_PREFIX`, `ttnn.generic_op`)",
                "Interleaved Vision+Token embed + 36-layer Qwen3-4B VLM (`hidden=2560`, `H_Q=32`, `H_KV=8`, "
                "GQA 4:1, `head_dim=128`, QK-RMSNorm, RoPE `theta=5e6`, SwiGLU `9728`, causal + image-block "
                "bidirectional attention mask) writing 36 per-layer K/V caches `[P, 1024]`.",
            ),
            (
                "Stage 3 (`MOLMO_EXPERT`, `ttnn.generic_op`)",
                "One-time 36-layer Context K/V projection (`1024 -> 768` + `RMSNorm(768)` + per-head `k_norm`) "
                "+ runtime `N` Euler steps (`1..16`, zero trace recapture via fixed-address 64 B `ctrl` + "
                "precomputed AdaLN `mod_tab`) of `action_embed` (`32 -> 768`) + 36-layer AdaLN-Zero DiT "
                "(`hidden=768`, `8` heads, `head_dim=96`, self-attn w/ QK-RMSNorm & exact 96D RoPE via `P_ROT96`, "
                "cross-attn w/ Q-RMSNorm, SwiGLU `3072`) + masked `final_layer` (`768 -> 32`), all 3 stages "
                "captured in one Metal trace per prompt bucket.",
            ),
        ],
        compiled_params=[
            ("worker_grid", "PI05_DISPATCH / TT_MK_DISPATCH", "11x10 (tensix) or 12x10 (eth)", "11x10"),
            ("num_cameras", "num_cameras", "1..3 (378x378 SigLIP bilinear RGB)", "2"),
            ("prompt_bucket", "prompt_buckets", "{512, 576, 640} total prefix tokens", "512/576/640"),
            ("action_row_bucket", "action_row_bucket", "32 (chunk_size=10)", "32"),
            ("math_fidelity", "mm_fidelity / att_fidelity", "HiFi2 / HiFi3", f"HiFi{mm_fidelity}"),
        ],
        runtime_params=[
            ("num_steps", "POST /predict.num_steps", "1..16 Euler steps (read inside trace, zero recapture)", str(num_steps)),
            ("dt", "computed as +1.0 / num_steps", "[0.0625, 1.0] (NOISE_AT_ZERO)", f"+{1.0 / num_steps:.4f}"),
            ("prompt_bucket", "POST /predict.prompt_bucket", "auto (smallest bucket >= seq_len) or explicit", "auto"),
            ("images", "POST /predict.images", "num_cameras x base64 RGB (auto-resized 378x378)", "2 cameras"),
            ("prompt", "POST /predict.prompt", "UTF-8 instruction (MolmoAct2 setup/control/state template)", "required"),
            ("state", "POST /predict.state", "8D robot state (masked QUANTILES norm -> 256 discrete bins)", "required"),
            ("seed", "POST /predict.seed", "optional int RNG seed for Gaussian N(0, 1) flow noise", "None"),
        ],
        preset_latencies=preset_latencies,
        kernel_digest=digest,
        demo_manifest=manifest,
        code_sources=code_sources,
        demo_dir=demo_dir,
        extra_tags=("molmoact2", "siglip", "qwen3", "flow-matching", "adaln", "libero"),
    )

    out_path = build_and_upload_hf_package(spec, stage_root, push=push)
    init_f = out_path / "code" / "tt_lerobot" / "__init__.py"
    if not init_f.exists():
        init_f.write_text('"""Standalone tt_lerobot namespace for molmoact2-base-p150."""\n')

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
    ap.add_argument("--weights", default="allenai/MolmoAct2-LIBERO-LeRobot")
    ap.add_argument("--base-weights", default="allenai/MolmoAct2")
    ap.add_argument("--hf-repo", default="changh95/molmoact2-base-p150")
    ap.add_argument("--stage-dir", default="/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/molmoact2-base-p150")
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--num-steps", type=int, default=8)
    ap.add_argument("--n-action-steps", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=280)
    ap.add_argument("--episodes-per-task", type=int, default=2)
    ap.add_argument("--mm-fidelity", type=int, default=2)
    ap.add_argument("--att-fidelity", type=int, default=2)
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
        mm_fidelity=args.mm_fidelity,
        att_fidelity=args.att_fidelity,
        push=not args.no_push,
    )


if __name__ == "__main__":
    main()
