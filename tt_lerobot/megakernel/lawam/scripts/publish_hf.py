# SPDX-License-Identifier: Apache-2.0
"""Assemble and upload the ``changh95/lawam-base-p150`` Hugging Face model package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tt_lerobot.megakernel.hf_package import HFPackageSpec, build_and_upload_hf_package
from tt_lerobot.megakernel.lawam.config import (
    DEFAULT_DEMO_WEIGHTS_REPO,
    DEFAULT_WEIGHTS_REPO,
    lawam_kernel_digest,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Build & publish changh95/lawam-base-p150 package.")
    p.add_argument("--hf-repo", type=str, default="changh95/lawam-base-p150")
    p.add_argument(
        "--out-root",
        type=str,
        default="/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/lawam-base-p150",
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
            f"bucket={int(r['bucket'])}, N={int(r['num_steps'])}",
            float(r["median_ms"]),
            float(r["p10_ms"]),
            float(r["p90_ms"]),
        )
        for r in presets_raw
    ]

    lawam_dir = Path(__file__).resolve().parent.parent
    common_py = lawam_dir.parent / "common.py"

    spec = HFPackageSpec(
        hf_repo=args.hf_repo,
        model_name="lawam-base-p150",
        model_display="LaWAM",
        model_family_tag="wam",
        base_weights_repo=DEFAULT_WEIGHTS_REPO,
        demo_weights_repo=DEFAULT_DEMO_WEIGHTS_REPO,
        license_name="mit",
        paper_arxiv="2606.15768",
        stages_summary=[
            ("VISION (`VisionMK`)", "Qwen3-VL-2B 24L ViT + DeepStack mergers (blocks 5, 11, 17, 23), 8-bank `bfloat8_b` + contention-free `NOC_1` horizontal relay, 2 cameras x 256 patches -> 128 x 2048 (`4.06 ms`, `2.16x` speedup)"),
            ("PREFIX (`PrefixMK`)", "Qwen3-VL-2B first 16 LM layers + final RMSNorm, 8-bank `bfloat8_b` + `HiFi2`/`LoFi` -> full `h_vlm [S_b, 2048]` (`3.61 ms`, `239.9 GB/s`)"),
            ("DINOV3 (`DINOv3MK`)", "DINOv3 ViT-B/16 11 active layers (`n=-2`) + LayerScale fold + 8-bank `bfloat8_b` -> `h_t [256, 768]` (`1.20 ms`)"),
            ("LAM_DECODER (`LAMDecoderMK`)", "Double-buffered 16-tile QFormer + 12L AdaLN LAMDecoderV2 (6-row parallel AdaLN) + `last_ln` -> predicted latent frame `h_{t+1} [256, 768]` (`1.75 ms`)"),
            ("DIT_PREP (`DiTPrepMK`)", "`enc_vlm` (2048 -> 768 + LN) + all 8 cross-attention layers' K/V (4 VLM + 4 Image) (`0.21 ms`)"),
            ("DIT_LOOP (`DiTLoopMK`)", "16L AlternateVLDiT x runtime `N` Euler steps with 8-bank `bfloat8_b`, 2-way parallel L1-resident cross-attention + 4-way parallel LN stats tree + `VectorMode::R` Horner GELU (`6.08 ms` @ `N=10`, `336.5 GB/s`, E2E PCC `0.9999`)"),
        ],
        compiled_params=[
            ("worker_grid", "PI05_DISPATCH / TT_MK_DISPATCH", "`11x10` (scalable tensix) or `12x10` (eth)", "11x10"),
            ("num_cameras", "LaWAMCompiledPreset.num_cameras", "2 (`agentview`, `wrist`)", "2"),
            ("prompt_buckets", "LaWAMCompiledPreset.buckets", "`(224, 256, 288, 320)`", "(224, 256, 288, 320)"),
            ("llm_layers", "LaWAMCompiledPreset.llm_layers", "16 (Qwen3-VL-2B first 16L)", "16"),
            ("dino_layers", "LaWAMCompiledPreset.dino_layers", "11 (DINOv3 `n=-2`)", "11"),
            ("lam_dec_layers", "LaWAMCompiledPreset.lam_dec_layers", "12 (LAMDecoderV2 AdaLN)", "12"),
            ("dit_layers", "LaWAMCompiledPreset.dit_layers", "16 (AlternateVLDiT)", "16"),
            ("action_horizon", "LaWAMCompiledPreset.action_horizon", "8 valid action tokens", "8"),
            ("mm_fidelity", "LaWAMCompiledPreset.mm_fidelity", "HiFi2 (`LoFi` on MLP/merger, `HiFi4` on stats/masks/QFormer)", "HiFi2"),
        ],
        runtime_params=[
            ("num_steps", "LaWAMRuntimeRequest.num_steps / POST /predict", "`1..16` (no recompile)", "10"),
            ("dt", "1.0 / num_steps", "`1/16 .. 1.0`", "0.1"),
            ("embodiment_id", "LaWAMRuntimeRequest.embodiment_id / POST /predict", "`0..31` (all 32 in DRAM arena)", "25"),
            ("prompt_bucket", "LaWAMRuntimeRequest.prompt_bucket / auto", "`224, 256, 288, 320`", "auto (224)"),
            ("seed", "LaWAMRuntimeRequest.seed / POST /predict", "int (deterministic noise)", "0"),
            ("images / prompt", "POST /predict (images, prompt)", "2 RGB frames + task string", "per request"),
        ],
        preset_latencies=preset_latencies,
        kernel_digest=lawam_kernel_digest(),
        demo_manifest=manifest,
        code_sources=[
            (lawam_dir, "lawam"),
            (lawam_dir / "server" / "app.py", "server/app.py"),
            (common_py, "common.py"),
        ],
        demo_dir=demo_dir,
        extra_tags=("world-action-model", "lawam", "qwen3-vl", "dinov3", "libero"),
    )

    staged = build_and_upload_hf_package(spec, stage_dir, push=not args.no_push)
    print(f"[publish_hf] Staged at: {staged}", flush=True)
    if not args.no_push:
        print(f"[publish_hf] Live URL: https://huggingface.co/{args.hf_repo}", flush=True)


if __name__ == "__main__":
    main()
