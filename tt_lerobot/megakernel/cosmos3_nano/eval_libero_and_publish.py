"""End-to-end verification, preset benchmarking, 20-episode LIBERO-Spatial closed-loop demo, FastAPI check, & HF publish.

Publishes ``changh95/cosmos3-nano-base-p150`` matching ``changh95/pi05-base-p150`` and ``changh95/cosmos3-edge-base-p150``.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from tt_lerobot.megakernel.cosmos3_nano import config as C
from tt_lerobot.megakernel.cosmos3_nano.model import Cosmos3NanoMegakernel
from tt_lerobot.megakernel.cosmos3_nano.server import create_app
from tt_lerobot.megakernel.hf_package import HFPackageSpec, build_and_upload_hf_package
from tt_lerobot.megakernel.libero_demo import run_libero_spatial_closed_loop_demo


def _smoke_test_fastapi(model: Cosmos3NanoMegakernel) -> Dict:
    """Verify FastAPI GET /health, GET /info, and POST /predict against live Blackhole model."""
    from fastapi.testclient import TestClient

    app = create_app(model)
    client = TestClient(app)

    r_h = client.get("/health")
    assert r_h.status_code == 200 and r_h.json() == {"status": "ok"}, r_h.text
    r_i = client.get("/info")
    assert r_i.status_code == 200 and r_i.json()["kernel_digest"] == model.kernel_digest, r_i.text

    def encode_png(arr: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    img = np.zeros((256, 256, 3), dtype=np.uint8)
    r_p = client.post(
        "/predict",
        json={
            "images": [encode_png(img), encode_png(img)],
            "prompt": "pick up the black bowl next to the plate and place it on the plate",
            "seed": 0,
            "num_steps": 10,
            "sampler": "unipc",
        },
    )
    assert r_p.status_code == 200, r_p.text
    body = r_p.json()
    assert len(body["actions"]) == 16 and len(body["actions"][0]) == 7, body
    assert body["prompt_bucket"] == 192 and body["num_steps"] == 10, body
    print(
        f"[fastapi] OK: /health=ok, /info=ok, /predict actions=16x7, "
        f"bucket={body['prompt_bucket']}, device={body['timing_ms']['inference']:.2f} ms, "
        f"e2e={body['timing_ms'].get('total', 0.0):.2f} ms",
        flush=True,
    )
    return body


def run_all(
    *,
    weights_repo: str = "lerobot/Cosmos3-Nano-Policy-LIBERO",
    stage_dir: str = "/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/cosmos3-nano-base-p150",
    hf_repo: str = "changh95/cosmos3-nano-base-p150",
    demo_work_dir: str = "/tmp/opt_cosmos3_nano_chip1/demo_work",
    demo_num_steps: int = 30,
    demo_sampler: str = "unipc",
    episodes_per_task: int = 2,
    max_steps: int = 260,
    push: bool = True,
    mm_fidelity: int = 2,
    att_fidelity: int = 2,
) -> Dict:
    out_root = Path(stage_dir)
    demo_work = Path(demo_work_dir)
    if demo_work.exists():
        shutil.rmtree(demo_work)
    demo_work.mkdir(parents=True, exist_ok=True)

    print(
        f"[cosmos3_nano] Loading {weights_repo} onto Blackhole "
        f"(demo_steps={demo_num_steps}, sampler={demo_sampler}, fid={mm_fidelity}/{att_fidelity})...",
        flush=True,
    )
    model = Cosmos3NanoMegakernel.from_pretrained(
        weights_repo,
        device_id=0,
        dispatch=os.environ.get("PI05_DISPATCH", "tensix"),
        num_steps=demo_num_steps,
        sampler=demo_sampler,
        mm_fidelity=mm_fidelity,
        att_fidelity=att_fidelity,
        warmup=True,
    )
    try:
        print(f"[cosmos3_nano] Warmed up! info={json.dumps(model.info(), indent=2)}", flush=True)

        # 1. Measure steady-state Metal trace replay latencies (VAE + prompt buckets x N in {1, 10, 30})
        preset_latencies: List[Tuple[str, float, float, float]] = []
        if model.vae_trace is not None:
            med_v, p10_v, p90_v = model.benchmark_vae(n_warmup=3, n_iters=15)
            preset_latencies.append(("vae_enc_192x320", med_v, p10_v, p90_v))
            print(
                f"[preset] {'vae_enc_192x320':22s}: median={med_v:7.2f} ms  p10={p10_v:7.2f} ms  p90={p90_v:7.2f} ms",
                flush=True,
            )

        for n_steps in (1, 10, 30):
            for pb in C.SUPPORTED_PROMPT_BUCKETS:
                med_f, p10_f, p90_f = model.benchmark_replay(
                    pb, num_steps=n_steps, sampler=demo_sampler, full_pipeline=True, n_warmup=3, n_iters=15
                )
                name_f = f"p{pb}_g288_n{n_steps}_full"
                preset_latencies.append((name_f, med_f, p10_f, p90_f))
                print(
                    f"[preset] {name_f:22s}: median={med_f:7.2f} ms  p10={p10_f:7.2f} ms  p90={p90_f:7.2f} ms",
                    flush=True,
                )
            # Also record cached-prompt VAE + GEN replay for default LIBERO bucket p192
            med_g, p10_g, p90_g = model.benchmark_replay(
                192, num_steps=n_steps, sampler=demo_sampler, full_pipeline=False, n_warmup=3, n_iters=15
            )
            name_g = f"p192_g288_n{n_steps}_gen"
            preset_latencies.append((name_g, med_g, p10_g, p90_g))
            print(
                f"[preset] {name_g:22s}: median={med_g:7.2f} ms  p10={p10_g:7.2f} ms  p90={p90_g:7.2f} ms",
                flush=True,
            )

        # 2. Smoke-test standalone FastAPI server endpoints before running LIBERO demo
        _smoke_test_fastapi(model)

        # 3. Restore demo runtime schedule & run 20-episode closed-loop LIBERO-Spatial MuJoCo demo
        model.reconfigure_runtime(num_steps=demo_num_steps, sampler=demo_sampler)
        call_counter = [0]
        device_ms_list: List[float] = []
        e2e_ms_list: List[float] = []

        def reset_ep() -> None:
            call_counter[0] = 0

        def predict_chunk_fn(obs: Dict) -> Tuple[np.ndarray, float]:
            seed_val = call_counter[0]
            call_counter[0] += 1
            pred = model.predict(
                images=[obs["agentview_rgb"], obs["wrist_rgb"]],
                instruction=obs["instruction"],
                seed=seed_val,
                reuse_prompt_kv=True,
            )
            device_ms_list.append(float(pred.device_ms))
            e2e_ms_list.append(float(pred.total_ms))
            return pred.actions, pred.device_ms

        backend_stamp = (
            f"Blackhole 3-stage persistent ttnn.generic_op megakernel "
            f"(C3N_VAE_ENC + C3N_PREFIX + C3N_GEN_DENOISE, Metal trace/bucket, "
            f"N={demo_num_steps} {demo_sampler.upper()}, grid={model.grid_x}x{model.grid_y}, "
            f"fid={mm_fidelity}/{att_fidelity}, digest={model.kernel_digest})"
        )
        manifest = run_libero_spatial_closed_loop_demo(
            model_slug="cosmos3_nano",
            model_display=f"Cosmos3-Nano (N={demo_num_steps})",
            weights_repo=weights_repo,
            backend_stamp=backend_stamp,
            predict_chunk_fn=predict_chunk_fn,
            output_demo_dir=demo_work,
            task_ids=tuple(range(10)),
            episodes_per_task=episodes_per_task,
            n_action_steps=16,
            max_steps=max_steps,
            record_task_ids=(0, 3, 5, 7),
            seed=1000,
            fps=20,
            reset_fn=reset_ep,
        )
        dev_arr = np.asarray(device_ms_list, dtype=np.float64)
        e2e_arr = np.asarray(e2e_ms_list, dtype=np.float64)
        manifest["device_ms_median"] = round(float(np.median(dev_arr)), 2) if len(dev_arr) else 0.0
        manifest["device_ms_p10"] = round(float(np.percentile(dev_arr, 10)), 2) if len(dev_arr) else 0.0
        manifest["device_ms_p90"] = round(float(np.percentile(dev_arr, 90)), 2) if len(dev_arr) else 0.0
        manifest["e2e_ms_median"] = round(float(np.median(e2e_arr)), 2) if len(e2e_arr) else 0.0
        manifest["e2e_ms_p10"] = round(float(np.percentile(e2e_arr, 10)), 2) if len(e2e_arr) else 0.0
        manifest["e2e_ms_p90"] = round(float(np.percentile(e2e_arr, 90)), 2) if len(e2e_arr) else 0.0
        print(
            f"[libero_spatial] DONE: {manifest['n_success']}/{manifest['n_episodes']} "
            f"({manifest['success_rate_pct']}%, CI95={manifest['wilson_ci95_pct']}) "
            f"device_ms={manifest['device_ms_median']} ms (p10={manifest['device_ms_p10']}, p90={manifest['device_ms_p90']}) "
            f"e2e_ms={manifest['e2e_ms_median']} ms (p10={manifest['e2e_ms_p10']}, p90={manifest['e2e_ms_p90']})",
            flush=True,
        )

        # 4. Assemble & optionally publish Hugging Face package to changh95/cosmos3-nano-base-p150
        pkg_dir = Path(__file__).resolve().parent
        common_py = pkg_dir.parent / "common.py"
        spec = HFPackageSpec(
            hf_repo=hf_repo,
            model_name="cosmos3-nano-base-p150",
            model_display="NVIDIA Cosmos3-Nano",
            model_family_tag="wam",
            base_weights_repo="nvidia/Cosmos3-Nano",
            demo_weights_repo=weights_repo,
            license_name="other",
            paper_arxiv="2501.03575",
            stages_summary=[
                (
                    "Stage 0 (`C3N_VAE_ENC`)",
                    "On-device frozen 1-frame Wan2.2 2D Causal VAE Encoder (`192x320 -> 96x160 -> 48x80 -> 24x40 -> 12x20`, 8-bank bfp8 convs + Associative FPU Shift + Pure-FPU AvgDown3D + `12x20` MidAttn + fused crop `10x20` / `quant_conv[:48]` / `(mu-mean)/std` + `2x2` patchify + masked fp32 splice directly into `X_VID[0..1, 0..5]`).",
                ),
                (
                    "Stage 1 (`C3N_PREFIX`)",
                    "On-device Token Embedding (`151936 x 4096`) + 36L Qwen3-VL Understanding Pathway (`H=4096`, `I=12288`, `H_Q=32`, `H_KV=8`, `HD=128`, `eps=1e-6`, 50/50 West/East bank-local DRAM, Dual-NoC `WF_Y=9`, Dual-NoC bidirectional 1-hop rings, 100% L1-resident activations, 1-pass 2-head `ROW_MOP` causal attention) -> 36 consolidated `(K_ALL, V_ALL)` caches.",
                ),
                (
                    "Stage 2 (`C3N_GEN_DENOISE`)",
                    "Persistent multi-step Flow-Matching Generation Denoising Loop (50/50 West/East bank-local DRAM, Dual-NoC `WF_Y=9`, Dual-NoC bidirectional 1-hop rings, 100% L1-resident activations across all 36L & all steps, 1-pass 2-head `ROW_MOP` joint bidirectional attention over `[PT | 9]`, exact on-device fp32 `UniPC` / `Euler` ODE step driven by runtime `CTRL_SCHED` with zero recompile & zero trace recapture).",
                ),
            ],
            compiled_params=[
                ("worker_grid", "TT_MK_DISPATCH / PI05_DISPATCH", "`11x10` (tensix scalable) or `12x10` (eth)", "11x10"),
                ("num_cameras", "num_cameras", "2 (third-person + wrist side-by-side canvas)", "2"),
                ("prompt_bucket", "prompt_buckets (understanding token budget)", "{128, 192, 224, 256}", "(128, 192, 224, 256)"),
                ("gen_row_bucket", "GEN_ROWS_PAD (tile-aligned [256 vid, 32 act])", "288 (GT=9)", "288"),
                ("mm_fidelity", "C3N_MM_FID", "HiFi2 (2) / HiFi3 (3)", str(mm_fidelity)),
                ("att_fidelity", "C3N_ATT_FID", "HiFi2 (2) / HiFi3 (3)", str(att_fidelity)),
            ],
            runtime_params=[
                ("num_steps", "num_steps (CTRL_SCHED + T_EMB, zero recapture)", "1..32", str(demo_num_steps)),
                ("sampler", "sampler (CTRL_SCHED coeffs, zero recapture)", "`unipc` or `euler`", demo_sampler),
                ("sampling_shift", "sampling_shift (flow sigma shift)", "> 0.0", "5.0"),
                ("dt", "dt (optional custom Euler step size)", "< 0.0", "auto"),
                ("prompt_bucket", "prompt_bucket (per-request trace select)", "{128, 192, 224, 256}", "auto"),
                ("images", "images ([agentview_rgb, wrist_rgb])", "2x RGB frames", "required"),
                ("prompt", "prompt (JSON-formatted Cosmos3 task caption)", "natural language", "required"),
                ("seed", "seed (fixed-address fp32 video + action noise)", "int", "0"),
            ],
            preset_latencies=preset_latencies,
            kernel_digest=model.kernel_digest,
            demo_manifest=manifest,
            code_sources=[
                (pkg_dir / "kernels", "tt_lerobot/megakernel/cosmos3_nano/kernels"),
                (pkg_dir / "__init__.py", "tt_lerobot/megakernel/cosmos3_nano/__init__.py"),
                (pkg_dir / "config.py", "tt_lerobot/megakernel/cosmos3_nano/config.py"),
                (pkg_dir / "weights.py", "tt_lerobot/megakernel/cosmos3_nano/weights.py"),
                (pkg_dir / "vae_program.py", "tt_lerobot/megakernel/cosmos3_nano/vae_program.py"),
                (pkg_dir / "prefix_program.py", "tt_lerobot/megakernel/cosmos3_nano/prefix_program.py"),
                (pkg_dir / "gen_program.py", "tt_lerobot/megakernel/cosmos3_nano/gen_program.py"),
                (pkg_dir / "model.py", "tt_lerobot/megakernel/cosmos3_nano/model.py"),
                (pkg_dir / "eval_libero_and_publish.py", "tt_lerobot/megakernel/cosmos3_nano/eval_libero_and_publish.py"),
                (pkg_dir / "server.py", "server/app.py"),
                (pkg_dir.parent / "__init__.py", "tt_lerobot/megakernel/__init__.py"),
                (common_py, "tt_lerobot/megakernel/common.py"),
            ],
            demo_dir=demo_work,
            extra_tags=("cosmos3", "cosmos3-nano", "qwen3-vl", "lerobot", "libero", "flow-matching", "unipc"),
        )
        pkg_root = build_and_upload_hf_package(spec, stage_dir=out_root, push=push)

        summary = {
            "hf_repo": f"https://huggingface.co/{hf_repo}",
            "kernel_digest": model.kernel_digest,
            "demo_num_steps": demo_num_steps,
            "demo_sampler": demo_sampler,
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
    parser.add_argument("--weights", default="lerobot/Cosmos3-Nano-Policy-LIBERO")
    parser.add_argument("--demo-steps", type=int, default=30)
    parser.add_argument("--demo-sampler", default="unipc", choices=("unipc", "euler"))
    parser.add_argument("--episodes-per-task", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=260)
    parser.add_argument("--no-push", action="store_true")
    parser.add_argument("--mm-fid", type=int, default=2)
    parser.add_argument("--att-fid", type=int, default=2)
    args = parser.parse_args()
    summary = run_all(
        weights_repo=args.weights,
        demo_num_steps=args.demo_steps,
        demo_sampler=args.demo_sampler,
        episodes_per_task=args.episodes_per_task,
        max_steps=args.max_steps,
        push=not args.no_push,
        mm_fidelity=args.mm_fid,
        att_fidelity=args.att_fid,
    )
    print("\n=== FINAL SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
