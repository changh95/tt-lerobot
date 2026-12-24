#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Package and publish ``changh95/pi0-fast-base-p150`` to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from tt_lerobot.megakernel.hf_package import HFPackageSpec, build_and_upload_hf_package
from tt_lerobot.megakernel.pi0_fast import pi0_fast_kernel_digest


def _generate_sample_media(media_dir: Path) -> None:
    """Save 2 real LIBERO-Spatial 224x224 sample PNGs (or clean placeholders) under ``media/``."""
    media_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.environ["MUJOCO_GL"] = "egl"
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        suite = benchmark.get_benchmark_dict()["libero_spatial"]()
        task = suite.get_task(0)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=224, camera_widths=224)
        env.seed(1000)
        env.reset()
        obs = env.set_init_state(suite.get_task_init_states(0)[0])
        for _ in range(10):
            obs, _, _, _ = env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]))
        env.close()
        Image.fromarray(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])).save(media_dir / "sample_base.png")
        Image.fromarray(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])).save(
            media_dir / "sample_wrist.png"
        )
    except Exception:
        Image.fromarray(np.full((224, 224, 3), 120, dtype=np.uint8)).save(media_dir / "sample_base.png")
        Image.fromarray(np.full((224, 224, 3), 80, dtype=np.uint8)).save(media_dir / "sample_wrist.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--pkg-root",
        default="/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/pi0-fast-base-p150",
    )
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args()

    pkg_root = Path(args.pkg_root)
    demo_stage = pkg_root / "demo_stage"
    bench_json = pkg_root / "preset_latencies.json"
    stage_dir = pkg_root / "package"

    demo_manifest = json.loads((demo_stage / "manifest.json").read_text())
    bench = json.loads(bench_json.read_text())
    digest = pi0_fast_kernel_digest()
    assert demo_manifest.get("kernel_digest") == digest, (
        f"Digest mismatch: demo={demo_manifest.get('kernel_digest')} vs current={digest}"
    )

    preset_latencies = []
    for row in bench["presets"]:
        L = row["prompt_bucket"]
        preset_latencies.append(
            (f"c2_l{L} (VISION+PREFIX prefill)", row["prefill_median_ms"], row["prefill_p10_ms"], row["prefill_p90_ms"])
        )
        preset_latencies.append(
            (
                f"c2_l{L} (FAST_DECODE 1 token)",
                row["decode_tok_median_ms"],
                row["decode_tok_p10_ms"],
                row["decode_tok_p90_ms"],
            )
        )
        preset_latencies.append(
            (
                f"c2_l{L} (full 35-tok chunk)",
                row["chunk35_median_ms"],
                row["chunk35_p10_ms"],
                row["chunk35_p90_ms"],
            )
        )

    src_root = Path("/home/ttuser/experiments/tt-lerobot/tt_lerobot/megakernel")
    pi0f_root = src_root / "pi0_fast"
    code_sources = [
        (src_root / "common.py", "tt_lerobot/megakernel/common.py"),
        (src_root / "__init__.py", "tt_lerobot/megakernel/__init__.py"),
        (pi0f_root / "__init__.py", "tt_lerobot/megakernel/pi0_fast/__init__.py"),
        (pi0f_root / "presets.py", "tt_lerobot/megakernel/pi0_fast/presets.py"),
        (pi0f_root / "pe_geometry.py", "tt_lerobot/megakernel/pi0_fast/pe_geometry.py"),
        (pi0f_root / "pe_host.py", "tt_lerobot/megakernel/pi0_fast/pe_host.py"),
        (pi0f_root / "pe_program.py", "tt_lerobot/megakernel/pi0_fast/pe_program.py"),
        (pi0f_root / "dec_geometry.py", "tt_lerobot/megakernel/pi0_fast/dec_geometry.py"),
        (pi0f_root / "dec_host.py", "tt_lerobot/megakernel/pi0_fast/dec_host.py"),
        (pi0f_root / "dec_program.py", "tt_lerobot/megakernel/pi0_fast/dec_program.py"),
        (pi0f_root / "model.py", "tt_lerobot/megakernel/pi0_fast/model.py"),
        (pi0f_root / "runner.py", "tt_lerobot/megakernel/pi0_fast/runner.py"),
        (pi0f_root / "kernels_pe", "tt_lerobot/megakernel/pi0_fast/kernels_pe"),
        (pi0f_root / "kernels_dec", "tt_lerobot/megakernel/pi0_fast/kernels_dec"),
        (pi0f_root / "server" / "app.py", "server/app.py"),
        (pi0f_root / "scripts" / "verify_pcc.py", "scripts/verify_pcc.py"),
        (pi0f_root / "scripts" / "bench_presets.py", "scripts/bench_presets.py"),
        (pi0f_root / "scripts" / "run_libero_demo.py", "scripts/run_libero_demo.py"),
    ]

    spec = HFPackageSpec(
        hf_repo="changh95/pi0-fast-base-p150",
        model_name="pi0-fast-base-p150",
        model_display="Pi-0-FAST",
        model_family_tag="vla",
        base_weights_repo="lerobot/pi0fast-base",
        demo_weights_repo="lerobot/pi0fast-libero",
        license_name="gemma",
        paper_arxiv="2501.09747",
        stages_summary=[
            (
                "VISION (`ttnn.generic_op`, 11×10 / 12×10)",
                "27-layer SigLIP-SO400M (`1152` width, `ROW_MOP` + `k_steps`, depth-4 `trid` weight feeder, 2-row batched FlashAttn, `bfp8` intermediates, folded LayerNorms) + multimodal projector.",
            ),
            (
                "PREFIX (`ttnn.generic_op`, 11×10 / 12×10)",
                "Language embedding + full 18-layer PaliGemma-2B prefill (`PE_RUN_LAST_MLP=1`, 1-pass non-chunked `W_VATTN`, 1-row `W_VFINAL`), writing all 18 `bfp8` K/V caches directly into permanent L1 (`~78 KB/core`) and extracting the BOS hidden state (`~20.5 ms` combined VISION+PREFIX).",
            ),
            (
                "FAST_DECODE (`ttnn.generic_op`, 11×10 / 12×10)",
                "Zero-global-barrier persistent multi-token 18-layer Gemma-2B autoregressive loop captured in ONE unified Metal trace with VISION+PREFIX: dynamic 1-column-per-DRAM-bank topology (`428.7 GB/s` sustained, `4.93–4.94 ms/tok`), continuous depth-8 `trid` `bfp8` streaming, overlapped RMSNorm & L1 `pre_kv` prefetch, and on-device `bf16` HiFi4 `FastVocabLMHead` + IEEE-754 greedy argmax with early `|` EOS exit.",
            ),
        ],
        compiled_params=[
            ("num_cameras", "PI0_FAST_NUM_IMAGES", "1, 2, 3", "2"),
            ("dispatch_profile", "PI05_DISPATCH", "`tensix` (11×10 scalable), `eth` (12×10 non-scalable)", "tensix"),
            ("prompt_bucket", "compiled per bucket", "32, 64, 128, 224 tokens", "auto-selected"),
            ("gemma_geometry", "dec_defs.hpp", "D_T=64, H_Q=8, H_KV=1, DH_T=8, MLP_T=512, N_LAYERS=18", "Gemma-2B"),
            ("max_decode_tiles", "MAX_DECODE_TILES", "8 tiles (256 decode tokens)", "8 (256 tokens)"),
            ("math_fidelity", "PE_MM_FID / DEC_MM_FID / ATT_FID", "HiFi2 / HiFi3", "VISION=3, PREFIX=2/3, DECODE=3/3"),
        ],
        runtime_params=[
            ("images", "POST /predict images", "num_cameras × 224×224 RGB", "required"),
            ("prompt / tokens", "POST /predict prompt / tokens", "1 .. 223 real tokens (+ BOS)", "required"),
            ("state", "POST /predict state", "proprioceptive vector (discretized into prompt)", "zeros"),
            ("prompt_bucket", "POST /predict prompt_bucket", "32, 64, 128, 224", "smallest fitting bucket"),
            ("cur_pos / token_id / step", "DRAM ctrl_buf (64 B)", "step 0..255, cur_pos 0..1279", "dynamic per decode token"),
            ("max_decoding_steps", "POST /predict max_decoding_steps", "1 .. 256 (stops early at `|`)", "96"),
            ("temperature", "POST /predict temperature", "0.0 (greedy) or > 0.0", "0.0"),
        ],
        preset_latencies=preset_latencies,
        kernel_digest=digest,
        demo_manifest=demo_manifest,
        code_sources=code_sources,
        demo_dir=demo_stage,
        extra_tags=("pi0-fast", "fast-tokenizer", "autoregressive", "paligemma", "libero"),
    )

    # First stage locally, add media/ + tt_lerobot/__init__.py, then push!
    out_dir = build_and_upload_hf_package(spec, stage_dir, push=False)
    (out_dir / "code" / "tt_lerobot" / "__init__.py").write_text("")
    _generate_sample_media(out_dir / "media")

    if not args.no_push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=spec.hf_repo, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=spec.hf_repo,
            repo_type="model",
            commit_message=(
                f"Publish {spec.model_name} modular persistent Blackhole megakernel + "
                f"LIBERO-Spatial demo ({demo_manifest['n_success']}/{demo_manifest['n_episodes']}, "
                f"median {demo_manifest['infer_ms_median']} ms, decode {demo_manifest['decode_per_token_ms_median']} ms/tok)"
            ),
        )
        print(f"[publish_hf] Successfully published https://huggingface.co/{spec.hf_repo}", flush=True)
    else:
        print(f"[publish_hf] Staged locally at {out_dir} (--no-push)", flush=True)


if __name__ == "__main__":
    main()
