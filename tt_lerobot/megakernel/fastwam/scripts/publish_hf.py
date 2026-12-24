# SPDX-License-Identifier: Apache-2.0
"""Assemble and upload the ``changh95/fastwam-base-p150`` Hugging Face model package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tt_lerobot.megakernel.fastwam.config import (
    DEFAULT_BASE_WEIGHTS_REPO,
    DEFAULT_DEMO_WEIGHTS_REPO,
    fastwam_kernel_digest,
)
from tt_lerobot.megakernel.hf_package import HFPackageSpec, build_and_upload_hf_package


def main() -> None:
    p = argparse.ArgumentParser(description="Build & publish changh95/fastwam-base-p150 package.")
    p.add_argument("--hf-repo", type=str, default="changh95/fastwam-base-p150")
    p.add_argument(
        "--out-root",
        type=str,
        default="/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/fastwam-base-p150",
    )
    p.add_argument("--no-push", action="store_true", help="Assemble local staging dir without uploading to HF.")
    args = p.parse_args()

    out_root = Path(args.out_root).resolve()
    demo_dir = out_root / "demo_stage"
    stage_dir = out_root / "package"
    manifest = json.loads((demo_dir / "manifest.json").read_text())
    presets_raw = json.loads((out_root / "preset_latencies.json").read_text())

    preset_latencies = [
        (
            f"ctx=160, N={int(r['num_steps'])} (shift={float(r['sigma_shift']):g})",
            float(r["median_ms"]),
            float(r["p10_ms"]),
            float(r["p90_ms"]),
        )
        for r in presets_raw
    ]

    fastwam_dir = Path(__file__).resolve().parent.parent
    common_py = fastwam_dir.parent / "common.py"

    spec = HFPackageSpec(
        hf_repo=args.hf_repo,
        model_name="fastwam-base-p150",
        model_display="FastWAM",
        model_family_tag="wam",
        base_weights_repo=DEFAULT_BASE_WEIGHTS_REPO,
        demo_weights_repo=DEFAULT_DEMO_WEIGHTS_REPO,
        license_name="apache-2.0",
        paper_arxiv="2603.16666",
        stages_summary=[
            (
                "VAE_ENC (`FastWAMVAEEncProgram`)",
                "Row-Aligned `TILE_LAYOUT` 2D-collapsed Wan2.2 VAE Encoder (associative FPU horizontal shift & stride-2 decimation, 8-bank `bfloat8_b` weight multicast, 100% FPU `AvgDown3D`, 392-token mid-attention) + folded `quant_conv` + `(mu-mean)/std` + `patch_embedding` (`5.26 ms`, `9.14x` speedup, PCC `0.999938`)",
            ),
            (
                "VIDEO_PREFILL (`FastWAMVideoPrefillProgram`)",
                "Dual-Group 88-core + 22 Dual-NoC swizzled 8-bank weight-feeder pipeline (Proprio encoder + Video/Action `text_embedding` + 30L Action cross-attention K/V prefill + 30L Wan2.2-TI2V-5B Video DiT, 100% DST-resident Case B FFN.2, L1 `CB_OPTAB`, 4x vertical KV multicast; `26.22 ms`, `273.7 GB/s` total DRAM)",
            ),
            (
                "ACTION_LOOP (`FastWAMActionLoopProgram`)",
                "Zero-global-barrier 3-Band Disjoint Linked Multi-Hub 30L ActionDiT (`D=1024, 24h x 128, F=4096`) x runtime `N` Euler steps (`1..16` via sealed 128B `fa/ctrl` in ONE unified Metal trace, continuous depth-4 `trid` 8-bank `bfloat8_b` streaming, distributed L1-resident 30L `bfp8` KV cache, L1 compact 1-row `VEC`/`step_mod`; `3.52 / 12.45 / 30.33 ms` for `N = 1 / 4 / 10`, `286.5 GB/s`, postprocessed PCC `0.999907`)",
            ),
        ],
        compiled_params=[
            ("worker_grid", "PI05_DISPATCH / TT_MK_DISPATCH", "`11x10` (scalable tensix) or `12x10` (eth)", "11x10"),
            ("num_cameras", "FastWAMCompiledPreset.num_cameras", "2 (`agentview`, `wrist`, 224x224 -> 224x448)", "2"),
            ("video_tokens", "FastWAMCompiledPreset.video_tokens", "98 valid (grid `1x7x14`, padded to 128)", "98"),
            ("context_bucket", "FastWAMCompiledPreset.context_bucket", "160 (128 UMT5 text + 1 proprio = 129 valid)", "160"),
            ("video_layers", "FastWAMCompiledPreset.video_layers", "30 (Wan2.2-TI2V-5B Video DiT, `bfloat8_b`)", "30"),
            ("action_layers", "FastWAMCompiledPreset.action_layers", "30 (ActionDiT MoT expert, `bfloat8_b`)", "30"),
            ("action_horizon", "FastWAMCompiledPreset.action_horizon", "32 action tokens (exact `M=1` tile)", "32"),
            ("mm_fidelity", "FastWAMCompiledPreset.mm_fidelity", "HiFi2 (`bfloat8_b` 8-bank arenas; HiFi4 on norm/attn reductions)", "HiFi2"),
        ],
        runtime_params=[
            ("num_steps", "FastWAMRuntimeRequest.num_steps / POST /predict", "`1..16` (no kernel recompile)", "10"),
            ("sigma_shift", "FastWAMRuntimeRequest.sigma_shift / POST /predict", "`> 0` (non-uniform Euler deltas)", "5.0"),
            ("seed", "FastWAMRuntimeRequest.seed / POST /predict", "int (deterministic action noise)", "42"),
            ("images / state / prompt", "POST /predict (images, state, prompt)", "2 RGB frames + 8-dim state + task string (UMT5 cached on host)", "per request"),
            ("postprocess", "POST /predict (postprocess)", "MIN_MAX unnormalize + gripper toggle `[-1]`", "true"),
        ],
        preset_latencies=preset_latencies,
        kernel_digest=fastwam_kernel_digest(),
        demo_manifest=manifest,
        code_sources=[
            (fastwam_dir, "fastwam"),
            (fastwam_dir / "server" / "app.py", "server/app.py"),
            (common_py, "common.py"),
        ],
        demo_dir=demo_dir,
        extra_tags=("world-action-model", "fastwam", "wan2.2", "mot", "flow-matching", "libero"),
    )

    staged = build_and_upload_hf_package(spec, stage_dir, push=not args.no_push)
    print(f"[publish_hf] Staged at: {staged}", flush=True)
    if not args.no_push:
        print(f"[publish_hf] Live URL: https://huggingface.co/{args.hf_repo}", flush=True)


if __name__ == "__main__":
    main()
