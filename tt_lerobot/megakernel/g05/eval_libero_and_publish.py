"""End-to-end verification, preset benchmarking, 20-episode LIBERO-Spatial closed-loop demo, & HF publish.

Publishes ``changh95/g05-base-p150`` matching ``changh95/pi05-base-p150`` and ``changh95/smolvla-base-p150``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from tt_lerobot.megakernel.hf_package import HFPackageSpec, build_and_upload_hf_package
from tt_lerobot.megakernel.libero_demo import run_libero_spatial_closed_loop_demo
from tt_lerobot.megakernel.g05.model import G05Megakernel


def run_all(
    *,
    weights_repo: str = "lerobot/g05_libero",
    stage_dir: str = "/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/g05-base-p150",
    hf_repo: str = "changh95/g05-base-p150",
    episodes_per_task: int = 2,
    push: bool = True,
    mm_fidelity: int = 2,
    att_fidelity: int = 2,
    demo_work_dir: str = "/tmp/g05_demo_work",
) -> Dict:
    out_root = Path(stage_dir)
    work_dir = Path(demo_work_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[g05] Loading {weights_repo} onto Blackhole device "
        f"(TT_VISIBLE_DEVICES={os.environ.get('TT_VISIBLE_DEVICES', '0')}, "
        f"mm_fid={mm_fidelity}, att_fid={att_fidelity})...",
        flush=True,
    )
    model = G05Megakernel.from_pretrained(
        weights_repo,
        device_id=0,
        dispatch=os.environ.get("PI05_DISPATCH", "tensix"),
        prompt_buckets=(64, 96, 128),
        num_steps=10,
        mm_fidelity=mm_fidelity,
        att_fidelity=att_fidelity,
        warmup=True,
    )
    try:
        print(f"[g05] Warmed up! info={json.dumps(model.info(), indent=2)}", flush=True)

        # 1. Measure preset replay latencies across prompt buckets (64, 96, 128 -> P=192, 224, 256) and N in {1, 5, 10}
        preset_latencies: List[Tuple[str, float, float, float]] = []
        for n_steps in (1, 5, 10):
            model.reconfigure_runtime_steps(n_steps)
            for pb in (64, 96, 128):
                med, p10, p90 = model.benchmark_replay(pb, n_warmup=5, n_iters=25)
                name = f"c2_l{pb}_s32_n{n_steps}"
                preset_latencies.append((name, med, p10, p90))
                print(f"[preset] {name:16s}: median={med:.2f} ms  p10={p10:.2f} ms  p90={p90:.2f} ms", flush=True)

        # Restore default N=10 for LIBERO-Spatial closed-loop evaluation
        model.reconfigure_runtime_steps(10)

        # 2. Closed-loop LIBERO-Spatial MuJoCo evaluation (all 10 tasks x episodes_per_task = 20 episodes!)
        call_counter = [0]
        e2e_ms_all: List[float] = []
        dev_ms_all: List[float] = []

        def reset_ep() -> None:
            call_counter[0] = 0

        def predict_chunk_fn(obs: Dict) -> Tuple[np.ndarray, float]:
            # Exact lerobot/g05_libero camera order: [observation.images.image, observation.images.wrist_image]
            seed_val = call_counter[0]
            call_counter[0] += 1
            pred = model.predict(
                images=[obs["agentview_rgb"], obs["wrist_rgb"]],
                instruction=obs["instruction"],
                state=obs["state"],
                seed=seed_val,
            )
            dev_ms_all.append(float(pred.device_ms))
            e2e_ms_all.append(float(pred.total_ms))
            return pred.actions, pred.device_ms

        backend_stamp = (
            f"Blackhole 3-stage persistent ttnn.generic_op megakernel "
            f"(G05_VISION + G05_PREFIX + G05_EXPERT, 1 Metal trace/bucket, "
            f"grid={model.grid_x}x{model.grid_y}, fid={mm_fidelity}/{att_fidelity}, "
            f"digest={model.kernel_digest})"
        )
        manifest = run_libero_spatial_closed_loop_demo(
            model_slug="g05",
            model_display="OpenGalaxea G0.5",
            weights_repo=weights_repo,
            backend_stamp=backend_stamp,
            predict_chunk_fn=predict_chunk_fn,
            output_demo_dir=work_dir,
            task_ids=tuple(range(10)),
            episodes_per_task=episodes_per_task,
            n_action_steps=model.n_action_steps,
            max_steps=220,
            record_task_ids=(0, 3, 5, 7),
            seed=1000,
            fps=20,
            reset_fn=reset_ep,
        )
        e2e_arr = np.asarray(e2e_ms_all, dtype=np.float64)
        dev_arr = np.asarray(dev_ms_all, dtype=np.float64)
        manifest["device_ms_median"] = round(float(np.median(dev_arr)), 3)
        manifest["device_ms_p10"] = round(float(np.percentile(dev_arr, 10)), 3)
        manifest["device_ms_p90"] = round(float(np.percentile(dev_arr, 90)), 3)
        manifest["e2e_ms_median"] = round(float(np.median(e2e_arr)), 3)
        manifest["e2e_ms_p10"] = round(float(np.percentile(e2e_arr, 10)), 3)
        manifest["e2e_ms_p90"] = round(float(np.percentile(e2e_arr, 90)), 3)
        print(
            f"[libero_spatial] DONE: {manifest['n_success']}/{manifest['n_episodes']} "
            f"({manifest['success_rate_pct']}%, CI95={manifest['wilson_ci95_pct']}) "
            f"device_ms={manifest['device_ms_median']} ms (p10={manifest['device_ms_p10']}, p90={manifest['device_ms_p90']}) | "
            f"e2e_ms={manifest['e2e_ms_median']} ms (p10={manifest['e2e_ms_p10']}, p90={manifest['e2e_ms_p90']})",
            flush=True,
        )

        # 3. Assemble & optionally push Hugging Face package to changh95/g05-base-p150
        g05_pkg_dir = Path(__file__).resolve().parent
        common_py = g05_pkg_dir.parent / "common.py"
        spec = HFPackageSpec(
            hf_repo=hf_repo,
            model_name="g05-base-p150",
            model_display="OpenGalaxea G0.5",
            model_family_tag="vla",
            base_weights_repo="lerobot/g05_base",
            demo_weights_repo=weights_repo,
            license_name="other",
            paper_arxiv="2509.00576",
            stages_summary=[
                (
                    "Stage 1 (`G05_VISION`)",
                    "Batched 24L Qwen3.5 Vision Tower (`256x256 -> 256 patches/cam`, `H=1024`, 16 heads, column-staggered 8-bank `bfp8`, boot-resident compact biases & 2D RoPE, 96-core 3-way KV-exchange `ROW_MOP` FlashAttn, hoisted Horner GELU) + `trid` `2x2` Spatial Merge + `bfp8` Merger MLP (`4.49 ms`).",
                ),
                (
                    "Stage 2 (`G05_PREFIX`)",
                    "On-device Proprio MLP + Multimodal Embed + 24L Hybrid Qwen3.5 VLM (`H=2048`, `MLP=6144`): 18 GatedDeltaNet linear-attention layers (`96-core` parallel `W_GDN_SCAN` with 1x `triangle_solve_tile` + FPU `ROW_MOP`, `LoFi` shift conv1d, fused `W_GDN_AB` + `Qwen3_5RMSNormGated`) + 6 Full-Attention layers (`bfp8` KV caches + 1D row KV multicast) (`8.03 ms`).",
                ),
                (
                    "Stage 3 (`G05_EXPERT`)",
                    "Zero-global-barrier 104-core continuous depth-4 `trid` 24L Qwen3.5 Flow Action Expert (`chunk_size=32 -> RT=1`, permanent-L1 fp32 residual `CB_XRES`, permanent L1-resident 6-layer `bfp8` KV cache, L1-resident compact AdaRMS modulators, fused L1-to-L1 `QKV -> QK-Norm/RoPE -> FlashAttn * sigmoid(Gate)`, 64B DRAM `ctrl_buf` for zero-recapture runtime `N` Euler steps `1..16`; `14.02 ms` @ `N=10`, `362.3 GB/s`).",
                ),
            ],
            compiled_params=[
                ("worker_grid", "TT_MK_DISPATCH / PI05_DISPATCH", "`11x10` (tensix scalable) or `12x10` (eth)", "11x10"),
                ("num_cameras", "num_cameras", "1..3", "2"),
                ("prompt_bucket", "prompt_buckets (non-image budget, P=128+bucket)", "{64, 96, 128} (P={192, 224, 256})", "(64, 96, 128)"),
                ("action_row_bucket", "action_row_bucket", "{32}", "32"),
                ("mm_fidelity", "G05_MM_FID", "HiFi2 (2) / HiFi3 (3)", str(mm_fidelity)),
                ("att_fidelity", "G05_ATT_FID", "HiFi2 (2) / HiFi3 (3)", str(att_fidelity)),
            ],
            runtime_params=[
                ("num_steps", "num_steps (64B DRAM ctrl_buf + L1 compact AdaRMS, zero recapture)", "1..16", "10"),
                ("dt", "dt (64B DRAM ctrl_buf f32_bits)", "(-1.0 / num_steps)", "-0.1"),
                ("prompt_bucket", "prompt_bucket (per-request trace select)", "{64, 96, 128}", "auto"),
                ("images", "images (fixed-address patches [512, 1536])", "num_cameras RGB frames", "required"),
                ("prompt / instruction", "prompt (fixed-address tok_src/masks/M-RoPE)", "natural language", "required"),
                ("state", "state (fixed-address state tile)", "float[7 or 8]", "required"),
                ("seed", "seed (fixed-address fp32 noise)", "int", "0"),
            ],
            preset_latencies=preset_latencies,
            kernel_digest=model.kernel_digest,
            demo_manifest=manifest,
            code_sources=[
                (g05_pkg_dir / "kernels", "tt_lerobot/megakernel/g05/kernels"),
                (g05_pkg_dir / "__init__.py", "tt_lerobot/megakernel/g05/__init__.py"),
                (g05_pkg_dir / "config.py", "tt_lerobot/megakernel/g05/config.py"),
                (g05_pkg_dir / "weights.py", "tt_lerobot/megakernel/g05/weights.py"),
                (g05_pkg_dir / "vision_program.py", "tt_lerobot/megakernel/g05/vision_program.py"),
                (g05_pkg_dir / "prefix_program.py", "tt_lerobot/megakernel/g05/prefix_program.py"),
                (g05_pkg_dir / "expert_program.py", "tt_lerobot/megakernel/g05/expert_program.py"),
                (g05_pkg_dir / "model.py", "tt_lerobot/megakernel/g05/model.py"),
                (g05_pkg_dir / "eval_libero_and_publish.py", "tt_lerobot/megakernel/g05/eval_libero_and_publish.py"),
                (g05_pkg_dir / "server.py", "server/app.py"),
                (g05_pkg_dir.parent / "__init__.py", "tt_lerobot/megakernel/__init__.py"),
                (common_py, "tt_lerobot/megakernel/common.py"),
            ],
            demo_dir=work_dir,
            extra_tags=("g05", "opengalaxea", "qwen3_5", "gated-deltanet", "lerobot", "libero", "flow-matching"),
        )
        pkg_root = build_and_upload_hf_package(spec, stage_dir=out_root, push=push)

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
    parser.add_argument("--weights", default="lerobot/g05_libero")
    parser.add_argument("--episodes-per-task", type=int, default=2)
    parser.add_argument("--no-push", action="store_true")
    parser.add_argument("--mm-fid", type=int, default=2)
    parser.add_argument("--att-fid", type=int, default=2)
    parser.add_argument("--demo-work-dir", default="/tmp/g05_demo_work")
    parser.add_argument("--stage-dir", default="/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/g05-base-p150")
    args = parser.parse_args()
    summary = run_all(
        weights_repo=args.weights,
        stage_dir=args.stage_dir,
        episodes_per_task=args.episodes_per_task,
        push=not args.no_push,
        mm_fidelity=args.mm_fid,
        att_fidelity=args.att_fid,
        demo_work_dir=args.demo_work_dir,
    )
    print("\n=== FINAL SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
