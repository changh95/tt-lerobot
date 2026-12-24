"""End-to-end verification, preset benchmarking, 20-episode LIBERO-Spatial closed-loop demo, & HF publish.

Publishes ``changh95/dm05-base-p150`` matching ``changh95/pi05-base-p150`` and ``changh95/vla-jepa-base-p150``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from tt_lerobot.megakernel.dm05.model import DM05Megakernel
from tt_lerobot.megakernel.hf_package import HFPackageSpec, build_and_upload_hf_package
from tt_lerobot.megakernel.libero_demo import run_libero_spatial_closed_loop_demo


def run_all(
    *,
    weights_repo: str = "lerobot/dm05_libero",
    stage_dir: str = "/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/dm05-base-p150",
    hf_repo: str = "changh95/dm05-base-p150",
    episodes_per_task: int = 2,
    push: bool = True,
    mm_fidelity: int = 2,
    att_fidelity: int = 2,
) -> Dict:
    out_root = Path(stage_dir)
    demo_work_dir = Path("/tmp/dm05_demo_work_chip2")
    if demo_work_dir.exists():
        shutil.rmtree(demo_work_dir)
    demo_work_dir.mkdir(parents=True, exist_ok=True)

    print(f"[dm05] Loading {weights_repo} onto Blackhole (mm_fid={mm_fidelity}, att_fid={att_fidelity})...", flush=True)
    model = DM05Megakernel.from_pretrained(
        weights_repo,
        device_id=0,
        dispatch=os.environ.get("PI05_DISPATCH", "tensix"),
        num_steps=10,
        mm_fidelity=mm_fidelity,
        att_fidelity=att_fidelity,
        warmup=True,
    )
    try:
        print(f"[dm05] Warmed up! info={json.dumps(model.info(), indent=2)}", flush=True)

        # 1. Measure preset replay latencies across prompt buckets (64, 128, 256) and N in {1, 5, 10}
        preset_latencies: List[Tuple[str, float, float, float]] = []
        for n_steps in (1, 5, 10):
            model.reconfigure_runtime_steps(n_steps)
            for pb in (64, 128, 256):
                med, p10, p90 = model.benchmark_replay(pb, n_warmup=5, n_iters=25)
                name = f"c2_l{pb}_s32_n{n_steps}"
                preset_latencies.append((name, med, p10, p90))
                print(f"[preset] {name:16s}: median={med:.2f} ms  p10={p10:.2f} ms  p90={p90:.2f} ms", flush=True)

        # Restore default N=10 for LIBERO-Spatial closed-loop evaluation
        model.reconfigure_runtime_steps(10)

        # 2. Closed-loop LIBERO-Spatial MuJoCo evaluation (all 10 tasks x episodes_per_task = 20 episodes!)
        call_counter = [0]
        device_latencies_ms: List[float] = []
        e2e_latencies_ms: List[float] = []

        def reset_ep() -> None:
            call_counter[0] = 0

        def predict_chunk_fn(obs: Dict) -> Tuple[np.ndarray, float]:
            # Exact lerobot/dm05_libero camera order: front = agentview, wrist = eye_in_hand
            seed_val = call_counter[0]
            call_counter[0] += 1
            pred = model.predict(
                images=[obs["agentview_rgb"], obs["wrist_rgb"]],
                instruction=obs["instruction"],
                state=obs["state"],
                seed=seed_val,
            )
            device_latencies_ms.append(float(pred.device_ms))
            e2e_latencies_ms.append(float(pred.total_ms))
            return pred.actions, pred.device_ms

        backend_stamp = (
            f"Blackhole 3-stage persistent ttnn.generic_op megakernel "
            f"(DM05_VISION + DM05_PREFIX + DM05_EXPERT, 1 Metal trace/bucket, "
            f"grid={model.grid_x}x{model.grid_y}, fid={mm_fidelity}/{att_fidelity}, "
            f"digest={model.kernel_digest})"
        )
        manifest = run_libero_spatial_closed_loop_demo(
            model_slug="dm05",
            model_display="DM0.5",
            weights_repo=weights_repo,
            backend_stamp=backend_stamp,
            predict_chunk_fn=predict_chunk_fn,
            output_demo_dir=demo_work_dir,
            task_ids=tuple(range(10)),
            episodes_per_task=episodes_per_task,
            n_action_steps=10,
            max_steps=280,
            record_task_ids=(0, 3, 5, 7),
            seed=1000,
            fps=20,
            reset_fn=reset_ep,
        )
        steady_dev = device_latencies_ms[2:] if len(device_latencies_ms) > 4 else device_latencies_ms
        steady_e2e = e2e_latencies_ms[2:] if len(e2e_latencies_ms) > 4 else e2e_latencies_ms
        dev_arr = np.asarray(steady_dev, dtype=np.float64) if steady_dev else np.array([0.0])
        e2e_arr = np.asarray(steady_e2e, dtype=np.float64) if steady_e2e else np.array([0.0])
        manifest["device_ms_median"] = round(float(np.median(dev_arr)), 2)
        manifest["device_ms_p10"] = round(float(np.percentile(dev_arr, 10)), 2)
        manifest["device_ms_p90"] = round(float(np.percentile(dev_arr, 90)), 2)
        manifest["e2e_ms_median"] = round(float(np.median(e2e_arr)), 2)
        manifest["e2e_ms_p10"] = round(float(np.percentile(e2e_arr, 10)), 2)
        manifest["e2e_ms_p90"] = round(float(np.percentile(e2e_arr, 90)), 2)
        manifest["e2e_ms_mean"] = round(float(np.mean(e2e_arr)), 2)
        print(
            f"[libero_spatial] DONE: {manifest['n_success']}/{manifest['n_episodes']} "
            f"({manifest['success_rate_pct']}%, CI95={manifest['wilson_ci95_pct']}) "
            f"device_ms={manifest['device_ms_median']} ms "
            f"(p10={manifest['device_ms_p10']}, p90={manifest['device_ms_p90']}) | "
            f"e2e_ms={manifest['e2e_ms_median']} ms "
            f"(p10={manifest['e2e_ms_p10']}, p90={manifest['e2e_ms_p90']})",
            flush=True,
        )

        # 3. Assemble & optionally push Hugging Face package to changh95/dm05-base-p150
        dm05_pkg_dir = Path(__file__).resolve().parent
        common_py = dm05_pkg_dir.parent / "common.py"
        spec = HFPackageSpec(
            hf_repo=hf_repo,
            model_name="dm05-base-p150",
            model_display="DM0.5",
            model_family_tag="vla",
            base_weights_repo="lerobot/dm05_base",
            demo_weights_repo=weights_repo,
            license_name="gemma",
            paper_arxiv="2607.00000",  # Dexmal DM0.5 release (https://www.dexmal.com/blog/dm0.5/index_en.html)
            stages_summary=[
                (
                    "Stage 1 (`DM05_VISION`)",
                    "2-camera batched 27L SigLIP-1152 (`2x1024 patches` in one pass, 96-core 1D KV multicast 2-row FlashAttn + deg-4 Horner GELU-tanh, bfp8 bank-striped arenas + depth-8 trid weight streaming) + affine PostLN + `2x2` FPU AvgPool (`256 tok/cam`) + `mm_soft_emb_norm` + `mm_input_projection` (`1152 -> 2560`, bf16) + on-device untilize in one persistent `ttnn.generic_op`.",
                ),
                (
                    "Stage 2 (`DM05_PREFIX`)",
                    "Interleaved text (`x50.5`) & vision (`x1.0`) on-device embedding + 34L Gemma3-4B (`H=2560`, `I=10240`, `H_Q=8`, `H_KV=4`, `HD=256`, fused W_VQKV+QK-Norm+sliding/full RoPE, fused PostNorm+RMS, 3-feeder 5x5 KV multicast FlashAttn, GeGLU, bfp8 weights/H_V/KV caches) -> 34 consolidated bfp8 K/V caches.",
                ),
                (
                    "Stage 3 (`DM05_EXPERT`)",
                    "Zero-global-barrier 64-core unified 8x8 Action Expert (`H=1024`, `I=4096`, `H_Q=8`, `H_KV=4`, `HD=256`): continuous depth-4 trid single-bank weight ring, permanent L1 fp32 residual `CB_XRES`, 32-core chunk-parallel FlashAttn with overlapped GQA-deduplicated bfp8 KV prefetch, compact L1-resident AdaRMSNorm modulators, and 64B DRAM `ctrl_buf` for zero-trace-recapture runtime `N` Euler steps (`1..16`).",
                ),
            ],
            compiled_params=[
                ("worker_grid", "TT_MK_DISPATCH / PI05_DISPATCH", "`11x10` (tensix scalable) or `12x10` (eth)", "11x10"),
                ("num_cameras", "num_cameras", "1..2", "2"),
                ("prompt_bucket", "prompt_buckets (text token budget)", "{64, 128, 256}", "(64, 128, 256)"),
                ("action_row_bucket", "action_row_bucket", "{32, 64}", "32"),
                ("mm_fidelity", "DM05_MM_FID", "HiFi2 (2) / HiFi3 (3)", str(mm_fidelity)),
                ("att_fidelity", "DM05_ATT_FID", "HiFi2 (2) / HiFi3 (3)", str(att_fidelity)),
            ],
            runtime_params=[
                ("num_steps", "num_steps (64B DRAM ctrl_buf + compact MOD_TAB, zero trace recapture)", "1..16", "10"),
                ("dt", "dt (64B DRAM ctrl_buf f32_bits)", "(-1.0 / num_steps)", "-0.1"),
                ("prompt_bucket", "prompt_bucket (per-request trace select)", "{64, 128, 256}", "auto"),
                ("images", "images (fixed-address im2col)", "num_cameras RGB frames (front, wrist)", "required"),
                ("prompt / instruction", "prompt (fixed-address tokens/mask/RoPE)", "natural language", "required"),
                ("state", "state (optional if add_state=True)", "float[<=32]", "optional"),
                ("seed", "seed (fixed-address fp32 noise)", "int", "0"),
            ],
            preset_latencies=preset_latencies,
            kernel_digest=model.kernel_digest,
            demo_manifest=manifest,
            code_sources=[
                (dm05_pkg_dir / "kernels", "tt_lerobot/megakernel/dm05/kernels"),
                (dm05_pkg_dir / "__init__.py", "tt_lerobot/megakernel/dm05/__init__.py"),
                (dm05_pkg_dir / "config.py", "tt_lerobot/megakernel/dm05/config.py"),
                (dm05_pkg_dir / "weights.py", "tt_lerobot/megakernel/dm05/weights.py"),
                (dm05_pkg_dir / "reference.py", "tt_lerobot/megakernel/dm05/reference.py"),
                (dm05_pkg_dir / "vision_program.py", "tt_lerobot/megakernel/dm05/vision_program.py"),
                (dm05_pkg_dir / "prefix_program.py", "tt_lerobot/megakernel/dm05/prefix_program.py"),
                (dm05_pkg_dir / "expert_program.py", "tt_lerobot/megakernel/dm05/expert_program.py"),
                (dm05_pkg_dir / "model.py", "tt_lerobot/megakernel/dm05/model.py"),
                (dm05_pkg_dir / "eval_libero_and_publish.py", "tt_lerobot/megakernel/dm05/eval_libero_and_publish.py"),
                (dm05_pkg_dir / "server.py", "server/app.py"),
                (dm05_pkg_dir.parent / "__init__.py", "tt_lerobot/megakernel/__init__.py"),
                (common_py, "tt_lerobot/megakernel/common.py"),
            ],
            demo_dir=demo_work_dir,
            extra_tags=("dm05", "gemma3", "lerobot", "libero", "flow-matching"),
        )
        pkg_root = build_and_upload_hf_package(spec, stage_dir=out_root, push=push)

        # Clean up paper link in README.md to point to official Dexmal DM0.5 release page
        readme_path = pkg_root / "README.md"
        readme_txt = readme_path.read_text().replace(
            "[arXiv:2607.00000](https://arxiv.org/abs/2607.00000)",
            "[Dexmal DM0.5 Technical Release](https://www.dexmal.com/blog/dm0.5/index_en.html)",
        )
        readme_path.write_text(readme_txt)
        if push:
            from huggingface_hub import HfApi

            HfApi().upload_file(
                path_or_fileobj=str(readme_path),
                path_in_repo="README.md",
                repo_id=hf_repo,
                repo_type="model",
                commit_message="Link official Dexmal DM0.5 release in README.md",
            )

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
    parser.add_argument("--weights", default="lerobot/dm05_libero")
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
