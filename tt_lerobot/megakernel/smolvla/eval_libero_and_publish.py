"""End-to-end verification, preset benchmarking, 20-episode LIBERO-Spatial closed-loop demo, & HF publish.

Publishes ``changh95/smolvla-base-p150`` matching ``changh95/pi05-base-p150`` and ``changh95/vla-jepa-base-p150``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from tt_lerobot.megakernel.hf_package import HFPackageSpec, build_and_upload_hf_package
from tt_lerobot.megakernel.libero_demo import run_libero_spatial_closed_loop_demo
from tt_lerobot.megakernel.smolvla.model import SmolVLAMegakernel


def run_all(
    *,
    weights_repo: str = "lerobot/smolvla_libero",
    stage_dir: str = "/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/smolvla-base-p150",
    hf_repo: str = "changh95/smolvla-base-p150",
    episodes_per_task: int = 2,
    push: bool = True,
    mm_fidelity: int = 2,
    att_fidelity: int = 2,
) -> Dict:
    out_root = Path(stage_dir)
    demo_work_dir = Path("/tmp/smolvla_demo_work_chip2")
    if demo_work_dir.exists():
        import shutil

        shutil.rmtree(demo_work_dir)
    demo_work_dir.mkdir(parents=True, exist_ok=True)

    print(f"[smolvla] Loading {weights_repo} onto Blackhole (mm_fid={mm_fidelity}, att_fid={att_fidelity})...", flush=True)
    model = SmolVLAMegakernel.from_pretrained(
        weights_repo,
        device_id=0,
        dispatch=os.environ.get("PI05_DISPATCH", "tensix"),
        num_steps=10,
        mm_fidelity=mm_fidelity,
        att_fidelity=att_fidelity,
        warmup=True,
    )
    try:
        print(f"[smolvla] Warmed up! info={json.dumps(model.info(), indent=2)}", flush=True)

        # 1. Measure preset replay latencies across prompt buckets (32, 64, 128) and N in {1, 5, 10}
        preset_latencies: List[Tuple[str, float, float, float]] = []
        for n_steps in (1, 5, 10):
            model.reconfigure_runtime_steps(n_steps)
            for pb in (32, 64, 128):
                med, p10, p90 = model.benchmark_replay(pb, n_warmup=5, n_iters=25)
                name = f"c2_l{pb}_s64_n{n_steps}"
                preset_latencies.append((name, med, p10, p90))
                print(f"[preset] {name:16s}: median={med:.2f} ms  p10={p10:.2f} ms  p90={p90:.2f} ms", flush=True)

        # Restore default N=10 for LIBERO-Spatial closed-loop evaluation
        model.reconfigure_runtime_steps(10)

        # 2. Closed-loop LIBERO-Spatial MuJoCo evaluation (all 10 tasks x episodes_per_task = 20 episodes!)
        call_counter = [0]

        def reset_ep() -> None:
            call_counter[0] = 0

        def predict_chunk_fn(obs: Dict) -> Tuple[np.ndarray, float]:
            # Exact lerobot/smolvla_libero camera order: camera1 = agentview, camera2 = wrist
            seed_val = call_counter[0]
            call_counter[0] += 1
            pred = model.predict(
                images=[obs["agentview_rgb"], obs["wrist_rgb"]],
                instruction=obs["instruction"],
                state=obs["state"],
                seed=seed_val,
            )
            return pred.actions, pred.device_ms

        backend_stamp = (
            f"Blackhole 3-stage persistent ttnn.generic_op megakernel "
            f"(SMOL_VISION + SMOL_PREFIX + SMOL_EXPERT, 1 Metal trace/bucket, "
            f"grid={model.grid_x}x{model.grid_y}, fid={mm_fidelity}/{att_fidelity}, "
            f"digest={model.kernel_digest})"
        )
        manifest = run_libero_spatial_closed_loop_demo(
            model_slug="smolvla",
            model_display="SmolVLA",
            weights_repo=weights_repo,
            backend_stamp=backend_stamp,
            predict_chunk_fn=predict_chunk_fn,
            output_demo_dir=demo_work_dir,
            task_ids=tuple(range(10)),
            episodes_per_task=episodes_per_task,
            n_action_steps=10,
            max_steps=220,
            record_task_ids=(0, 3, 5, 7),
            seed=1000,
            fps=20,
            reset_fn=reset_ep,
        )
        print(
            f"[libero_spatial] DONE: {manifest['n_success']}/{manifest['n_episodes']} "
            f"({manifest['success_rate_pct']}%, CI95={manifest['wilson_ci95_pct']}) "
            f"median={manifest['infer_ms_median']} ms (p10={manifest['infer_ms_p10']}, p90={manifest['infer_ms_p90']})",
            flush=True,
        )

        # 3. Assemble & optionally push Hugging Face package to changh95/smolvla-base-p150
        smolvla_pkg_dir = Path(__file__).resolve().parent
        common_py = smolvla_pkg_dir.parent / "common.py"
        spec = HFPackageSpec(
            hf_repo=hf_repo,
            model_name="smolvla-base-p150",
            model_display="SmolVLA",
            model_family_tag="vla",
            base_weights_repo="lerobot/smolvla_base",
            demo_weights_repo=weights_repo,
            license_name="apache-2.0",
            paper_arxiv="2506.01844",
            stages_summary=[
                (
                    "Stage 1 (`SMOL_VISION`)",
                    "12L SigLIP-768 (`512x512 -> 1024 patches`, 1D row/col head multicast FlashAttn + Horner GELU-tanh) + `4x4` tile-level pixel-shuffle (`64 tokens/cam`) + linear connector (`12288 -> 960`) in one persistent `ttnn.generic_op`.",
                ),
                (
                    "Stage 2 (`SMOL_PREFIX`)",
                    "On-device language embedding (`sqrt(960)`) + state projection + 16L SmolVLM2 Llama (`H=960`, `H_Q=15`, `H_KV=5`, `HD=64`, SwiGLU, RoPE `10_000`) + odd-layer Expert cross-attention K/V pre-projection -> 16 K/V caches.",
                ),
                (
                    "Stage 3 (`SMOL_EXPERT`)",
                    "Fused `action_in_proj + action_time_mlp` + 16L alternating self-attn (even, causal) & cross-attn (odd) Action Expert (`H=720 -> 736`, fused 5-op/layer permanent L1 residual + hub-gather single-packet multicast + bfp8 bank-striped arenas) x runtime `N` Euler steps (`1..16`).",
                ),
            ],
            compiled_params=[
                ("worker_grid", "TT_MK_DISPATCH / PI05_DISPATCH", "`11x10` (tensix scalable) or `12x10` (eth)", "11x10"),
                ("num_cameras", "num_cameras", "1..3", "2"),
                ("prompt_bucket", "prompt_buckets", "{32, 64, 128}", "(32, 64, 128)"),
                ("action_row_bucket", "action_row_bucket", "{32, 64}", "64"),
                ("mm_fidelity", "SMOLVLA_MM_FID", "HiFi2 (2) / HiFi3 (3)", str(mm_fidelity)),
                ("att_fidelity", "SMOLVLA_ATT_FID", "HiFi2 (2) / HiFi3 (3)", str(att_fidelity)),
            ],
            runtime_params=[
                ("num_steps", "num_steps (common_rt_arg + step_bias)", "1..16", "10"),
                ("dt", "dt (common_rt_arg f32_bits)", "(-1.0 / num_steps)", "-0.1"),
                ("prompt_bucket", "prompt_bucket (per-request trace select)", "{32, 64, 128}", "auto"),
                ("images", "images (fixed-address im2col)", "num_cameras RGB frames", "required"),
                ("prompt / instruction", "prompt (fixed-address tokens/mask/RoPE)", "natural language", "required"),
                ("state", "state (fixed-address state_2t)", "float[<=32]", "required"),
                ("seed", "seed (fixed-address fp32 noise)", "int", "0"),
            ],
            preset_latencies=preset_latencies,
            kernel_digest=model.kernel_digest,
            demo_manifest=manifest,
            code_sources=[
                (smolvla_pkg_dir / "kernels", "tt_lerobot/megakernel/smolvla/kernels"),
                (smolvla_pkg_dir / "__init__.py", "tt_lerobot/megakernel/smolvla/__init__.py"),
                (smolvla_pkg_dir / "config.py", "tt_lerobot/megakernel/smolvla/config.py"),
                (smolvla_pkg_dir / "weights.py", "tt_lerobot/megakernel/smolvla/weights.py"),
                (smolvla_pkg_dir / "reference.py", "tt_lerobot/megakernel/smolvla/reference.py"),
                (smolvla_pkg_dir / "vision_program.py", "tt_lerobot/megakernel/smolvla/vision_program.py"),
                (smolvla_pkg_dir / "prefix_program.py", "tt_lerobot/megakernel/smolvla/prefix_program.py"),
                (smolvla_pkg_dir / "expert_program.py", "tt_lerobot/megakernel/smolvla/expert_program.py"),
                (smolvla_pkg_dir / "model.py", "tt_lerobot/megakernel/smolvla/model.py"),
                (smolvla_pkg_dir / "eval_libero_and_publish.py", "tt_lerobot/megakernel/smolvla/eval_libero_and_publish.py"),
                (smolvla_pkg_dir / "server.py", "server/app.py"),
                (smolvla_pkg_dir.parent / "__init__.py", "tt_lerobot/megakernel/__init__.py"),
                (common_py, "tt_lerobot/megakernel/common.py"),
            ],
            demo_dir=demo_work_dir,
            extra_tags=("smolvla", "lerobot", "libero", "flow-matching"),
        )
        pkg_root = build_and_upload_hf_package(spec, stage_dir=out_root, push=push)

        # Save summary JSON inside stage_dir for easy inspection
        summary = {
            "hf_repo": f"https://huggingface.co/{hf_repo}",
            "kernel_digest": model.kernel_digest,
            "preset_latencies": [
                {"preset": n, "median_ms": m, "p10_ms": p10, "p90_ms": p90}
                for n, m, p10, p90 in preset_latencies
            ],
            "demo_manifest": {k: v for k, v in manifest.items() if k != "episodes"},
            "package_dir": str(pkg_root),
            "pushed": push,
        }
        (pkg_root / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary
    finally:
        model.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="lerobot/smolvla_libero")
    parser.add_argument("--episodes-per-task", type=int, default=2)
    parser.add_argument("--no-push", action="store_true")
    parser.add_argument("--mm-fid", type=int, default=2)
    parser.add_argument("--att-fid", type=int, default=2)
    args = parser.parse_args()
    summary = run_all(
        weights_repo=args.weights,
        episodes_per_task=args.episodes_per_task,
        push=not args.no_push,
        mm_fidelity=args.mm_fid,
        att_fidelity=args.att_fid,
    )
    print("\n=== FINAL SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
