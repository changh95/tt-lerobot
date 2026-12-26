# SPDX-License-Identifier: Apache-2.0
"""End-to-end verification, preset benchmarking, 20-episode LIBERO-Spatial closed-loop demo, & HF staging for VLA-JEPA."""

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
from tt_lerobot.megakernel.vla_jepa.config import DEFAULT_BUCKETS, DEFAULT_DEMO_WEIGHTS_REPO, DEFAULT_NUM_STEPS
from tt_lerobot.megakernel.vla_jepa.model import VLAJEPAMegakernel


def run_all(
    *,
    weights_repo: str = DEFAULT_DEMO_WEIGHTS_REPO,
    stage_dir: str = "/tmp/opt_vla_jepa_chip0/hf_stage",
    hf_repo: str = "changh95/vla-jepa-base-p150",
    episodes_per_task: int = 2,
    num_steps: int = DEFAULT_NUM_STEPS,
    push: bool = False,
    mm_fidelity: int = 2,
    att_fidelity: int = 2,
    expert_mlp_fidelity: str = "LoFi",
    demo_work_dir: str = "/tmp/opt_vla_jepa_chip0/demo_work",
) -> Dict:
    out_root = Path(stage_dir)
    work_dir = Path(demo_work_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[vla_jepa] Loading {weights_repo} onto Blackhole device "
        f"(TT_VISIBLE_DEVICES={os.environ.get('TT_VISIBLE_DEVICES', '0')}, "
        f"mm_fid={mm_fidelity}, att_fid={att_fidelity}, exp_mlp_fid={expert_mlp_fidelity})...",
        flush=True,
    )
    model = VLAJEPAMegakernel.from_pretrained(
        weights_repo,
        device_id=0,
        dispatch=os.environ.get("TT_MK_DISPATCH", os.environ.get("PI05_DISPATCH", "tensix")),
        buckets=DEFAULT_BUCKETS,
        num_steps=num_steps,
        mm_fidelity=mm_fidelity,
        att_fidelity=att_fidelity,
        expert_mlp_fidelity=expert_mlp_fidelity,
        warmup=True,
    )
    try:
        print(f"[vla_jepa] Warmed up! info={json.dumps(model.info(), indent=2)}", flush=True)

        # 1. Measure preset replay latencies across all buckets & runtime N in {1, 4, 10} (ZERO trace recapture!)
        preset_latencies: List[Tuple[str, float, float, float]] = []
        for n_steps in (1, 4, 10):
            model.reconfigure_runtime_steps(n_steps)
            for b in DEFAULT_BUCKETS:
                med, p10, p90 = model.benchmark_replay(b, n_warmup=5, n_iters=25)
                name = f"c2_b{b}_n{n_steps}"
                preset_latencies.append((name, med, p10, p90))
                print(f"[preset] {name:14s}: median={med:.2f} ms  p10={p10:.2f} ms  p90={p90:.2f} ms", flush=True)

        # Restore requested num_steps and measure isolated stages on b256
        model.reconfigure_runtime_steps(num_steps)
        stages = model.benchmark_stages(256, num_steps=num_steps, n_warmup=5, n_iters=25)
        print(f"[stages b256 N={num_steps}] {json.dumps(stages, indent=2)}", flush=True)

        # 2. Closed-loop LIBERO-Spatial MuJoCo evaluation (10 tasks x episodes_per_task = 20 episodes!)
        call_counter = [0]
        ep_counter = [0]
        e2e_ms_all: List[float] = []
        dev_ms_all: List[float] = []
        pre_ms_all: List[float] = []

        def reset_ep() -> None:
            ep_counter[0] += 1
            call_counter[0] = 0

        def predict_chunk_fn(obs: Dict) -> Tuple[np.ndarray, float]:
            seed_val = ep_counter[0] * 1000 + call_counter[0]
            call_counter[0] += 1
            pred = model.predict(
                images=[obs["agentview_rgb"], obs["wrist_rgb"]],
                instruction=obs["instruction"],
                state=obs["state"],
                seed=seed_val,
            )
            dev_ms_all.append(float(pred.device_ms))
            e2e_ms_all.append(float(pred.total_ms))
            pre_ms_all.append(float(pred.preprocess_ms))
            return pred.actions, pred.device_ms

        backend_stamp = (
            f"Blackhole 3-stage persistent 8-bank bfp8 ttnn.generic_op megakernel "
            f"(VISION + PREFIX + EXPERT, 1 Metal trace/bucket, zero-recapture N={num_steps}, "
            f"grid={model.grid_x}x{model.grid_y}, fid={mm_fidelity}/{att_fidelity}, "
            f"digest={model.kernel_digest})"
        )
        manifest = run_libero_spatial_closed_loop_demo(
            model_slug="vla_jepa",
            model_display="VLA-JEPA",
            weights_repo=weights_repo,
            backend_stamp=backend_stamp,
            predict_chunk_fn=predict_chunk_fn,
            output_demo_dir=work_dir,
            task_ids=tuple(range(10)),
            episodes_per_task=episodes_per_task,
            n_action_steps=model.n_action_steps,
            max_steps=250,
            record_task_ids=(0, 3, 5, 7),
            seed=1000,
            fps=20,
            reset_fn=reset_ep,
        )
        dev_arr = np.asarray(dev_ms_all[2:] if len(dev_ms_all) > 4 else dev_ms_all, dtype=np.float64)
        e2e_arr = np.asarray(e2e_ms_all[2:] if len(e2e_ms_all) > 4 else e2e_ms_all, dtype=np.float64)
        pre_arr = np.asarray(pre_ms_all[2:] if len(pre_ms_all) > 4 else pre_ms_all, dtype=np.float64)
        manifest["device_ms_median"] = round(float(np.median(dev_arr)), 3)
        manifest["device_ms_p10"] = round(float(np.percentile(dev_arr, 10)), 3)
        manifest["device_ms_p90"] = round(float(np.percentile(dev_arr, 90)), 3)
        manifest["e2e_ms_median"] = round(float(np.median(e2e_arr)), 3)
        manifest["e2e_ms_p10"] = round(float(np.percentile(e2e_arr, 10)), 3)
        manifest["e2e_ms_p90"] = round(float(np.percentile(e2e_arr, 90)), 3)
        manifest["preprocess_ms_median"] = round(float(np.median(pre_arr)), 3)
        (work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(
            f"[libero_spatial] DONE: {manifest['n_success']}/{manifest['n_episodes']} "
            f"({manifest['success_rate_pct']}%, CI95={manifest['wilson_ci95_pct']}) | "
            f"device_ms={manifest['device_ms_median']} ms (p10={manifest['device_ms_p10']}, p90={manifest['device_ms_p90']}) | "
            f"e2e_ms={manifest['e2e_ms_median']} ms (p10={manifest['e2e_ms_p10']}, p90={manifest['e2e_ms_p90']}) | "
            f"pre_ms={manifest['preprocess_ms_median']} ms",
            flush=True,
        )

        # 3. Assemble HF staging package
        pkg_dir = Path(__file__).resolve().parent
        common_py = pkg_dir.parent / "common.py"
        spec = HFPackageSpec(
            hf_repo=hf_repo,
            model_name="vla-jepa-base-p150",
            model_display="VLA-JEPA",
            model_family_tag="vla",
            base_weights_repo="lerobot/VLA-JEPA-Pretrain",
            demo_weights_repo=weights_repo,
            license_name="apache-2.0",
            paper_arxiv="2602.10098",
            stages_summary=[
                (
                    "Stage 1 (`VISION`)",
                    "24L Qwen3-VL-2B Vision Tower + 3 DeepStack & Final Mergers (`256x256 -> 256 patches/cam`, 8-bank `WIDTH_SHARDED` `bfloat8_b`, `_round_bfp8` exact LN colsum, 40-slot ring, Row-Hub unicast gather + horizontal `relay_row`, `2x2`/`1x2` subblock matmuls, Horner GELU-tanh/erf).",
                ),
                (
                    "Stage 2 (`PREFIX`)",
                    "28L Qwen3-VL-2B LM -> pre-final-norm `cond [32, 2048]` (8-bank `WIDTH_SHARDED` `bfloat8_b`, 54-slot ring, Row-Hub unicast gather + `relay_row`, `bfp8` `CB_INF`/`CB_FO`, `ct_dim=2/4`, half-sync SwiGLU, layer-27 last-row-tile-only).",
                ),
                (
                    "Stage 3 (`EXPERT`)",
                    "16L DiT-B (`inner=768`, 12 heads, `RT=2`) x runtime `N` Euler steps on `8x6 = 48` cores (0.00% 8-bank `WIDTH_SHARDED` `bfloat8_b` imbalance, L1-resident cross K/V, 3-way tree LN stats, `bfp8` L1 exchanges, `2x2`/`1x2` subblock matmuls, 64B DRAM `ctrl_buf` for zero-recapture runtime `N=1..16`).",
                ),
            ],
            compiled_params=[
                ("worker_grid", "TT_MK_DISPATCH / PI05_DISPATCH", "`11x10` (tensix scalable) or `12x10` (eth)", f"{model.grid_x}x{model.grid_y}"),
                ("num_cameras", "num_cameras", "1..2", "2"),
                ("prompt_buckets", "buckets", "(224, 256, 288, 320)", str(DEFAULT_BUCKETS)),
                ("mm_fidelity", "mm_fidelity", "HiFi2 (2) / HiFi3 (3)", str(mm_fidelity)),
            ],
            runtime_params=[
                ("num_steps", "num_steps (64B DRAM ctrl_buf + sealed step_mod/enc_bias, zero recapture)", "1..16", str(num_steps)),
                ("dt", "dt (64B DRAM ctrl_buf f32_bits)", "1.0 / num_steps", str(round(1.0 / num_steps, 4))),
                ("prompt_bucket", "prompt_bucket (per-request Metal trace select)", "{224, 256, 288, 320}", "auto"),
                ("images", "images (separable 1D matrix resize + patchify < 0.5 ms)", "2 RGB cameras", "required"),
                ("instruction", "instruction (cached mRoPE/mask/embed)", "natural language", "required"),
                ("state", "state (MEAN_STD normalized, LIBERO)", "float[8]", "required for LIBERO"),
                ("seed", "seed (fp32 flow-matching noise)", "int", "0"),
            ],
            preset_latencies=preset_latencies,
            kernel_digest=model.kernel_digest,
            demo_manifest=manifest,
            code_sources=[
                (pkg_dir / "mk_vision", "tt_lerobot/megakernel/vla_jepa/mk_vision"),
                (pkg_dir / "mk_prefix", "tt_lerobot/megakernel/vla_jepa/mk_prefix"),
                (pkg_dir / "mk_expert", "tt_lerobot/megakernel/vla_jepa/mk_expert"),
                (pkg_dir / "__init__.py", "tt_lerobot/megakernel/vla_jepa/__init__.py"),
                (pkg_dir / "config.py", "tt_lerobot/megakernel/vla_jepa/config.py"),
                (pkg_dir / "weights.py", "tt_lerobot/megakernel/vla_jepa/weights.py"),
                (pkg_dir / "preprocess.py", "tt_lerobot/megakernel/vla_jepa/preprocess.py"),
                (pkg_dir / "model.py", "tt_lerobot/megakernel/vla_jepa/model.py"),
                (pkg_dir / "eval_libero_and_publish.py", "tt_lerobot/megakernel/vla_jepa/eval_libero_and_publish.py"),
                (pkg_dir / "server.py", "server/app.py"),
                (pkg_dir.parent / "__init__.py", "tt_lerobot/megakernel/__init__.py"),
                (common_py, "tt_lerobot/megakernel/common.py"),
            ],
            demo_dir=work_dir,
            extra_tags=("vla-jepa", "qwen3-vl", "dit-b", "lerobot", "libero", "flow-matching", "bfp8"),
        )
        pkg_root = build_and_upload_hf_package(spec, stage_dir=out_root, push=push)

        summary = {
            "hf_repo": f"https://huggingface.co/{hf_repo}",
            "kernel_digest": model.kernel_digest,
            "stages_b256": stages,
            "preset_latencies": [
                {"preset": n, "median_ms": m, "p10_ms": p10, "p90_ms": p90}
                for n, m, p10, p90 in preset_latencies
            ],
            "demo_manifest": manifest,
            "package_dir": str(pkg_root),
            "pushed": push,
        }
        (pkg_root / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary
    finally:
        model.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=DEFAULT_DEMO_WEIGHTS_REPO)
    parser.add_argument("--episodes-per-task", type=int, default=2)
    parser.add_argument("--num-steps", type=int, default=DEFAULT_NUM_STEPS)
    parser.add_argument("--no-push", action="store_true", default=True)
    parser.add_argument("--push", action="store_true", default=False)
    parser.add_argument("--mm-fid", type=int, default=2)
    parser.add_argument("--att-fid", type=int, default=2)
    parser.add_argument("--exp-mlp-fid", default="LoFi")
    parser.add_argument("--demo-work-dir", default="/tmp/opt_vla_jepa_chip0/demo_work")
    parser.add_argument("--stage-dir", default="/tmp/opt_vla_jepa_chip0/hf_stage")
    args = parser.parse_args()
    summary = run_all(
        weights_repo=args.weights,
        stage_dir=args.stage_dir,
        episodes_per_task=args.episodes_per_task,
        num_steps=args.num_steps,
        push=bool(args.push),
        mm_fidelity=args.mm_fid,
        att_fidelity=args.att_fid,
        expert_mlp_fidelity=args.exp_mlp_fid,
        demo_work_dir=args.demo_work_dir,
    )
    print("\n=== FINAL SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "demo_manifest"}, indent=2))


if __name__ == "__main__":
    main()
