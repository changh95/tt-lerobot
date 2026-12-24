# SPDX-License-Identifier: Apache-2.0
"""End-to-end verification, preset benchmarking, 20-episode LIBERO-Spatial closed-loop demo, & HF publish.

Publishes ``changh95/longwam-base-p150`` matching ``changh95/pi05-base-p150`` and ``changh95/g05-base-p150``.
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

from tt_lerobot.megakernel.hf_package import HFPackageSpec, build_and_upload_hf_package
from tt_lerobot.megakernel.libero_demo import run_libero_spatial_closed_loop_demo
from tt_lerobot.megakernel.longwam import LongWAMMegakernel, config as C


def _smoke_test_fastapi(model: LongWAMMegakernel, sample_instruction: str) -> Dict:
    """Verify FastAPI ``/health``, ``/info``, ``/reset``, and ``/predict`` against live Blackhole model."""
    from fastapi.testclient import TestClient

    from tt_lerobot.megakernel.longwam.server.app import app

    app.state.longwam.model = model
    app.state.longwam.ready = True
    app.state.longwam.error = None

    client = TestClient(app)
    r_h = client.get("/health")
    assert r_h.status_code == 200 and r_h.json()["status"] == "ok", r_h.text
    r_i = client.get("/info")
    assert r_i.status_code == 200 and r_i.json()["status"] == "ok", r_i.text
    r_r = client.post("/reset")
    assert r_r.status_code == 200, r_r.text

    buf = io.BytesIO()
    Image.fromarray(np.full((256, 256, 3), 128, dtype=np.uint8)).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    r_p = client.post(
        "/predict",
        json={
            "images": [b64, b64],
            "prompt": sample_instruction,
            "state": [0.0, 0.0, 0.5, 2.0, 0.0, 0.0, 0.02, -0.02],
            "seed": 1,
            "num_steps": 4,
            "imagine_steps": 4,
            "reset": True,
        },
    )
    assert r_p.status_code == 200, r_p.text
    body = r_p.json()
    assert len(body["actions"]) == C.ACTION_HORIZON and len(body["actions"][0]) == C.ACTION_DIM
    model.reset()
    return {"health": r_h.json(), "predict_timing_ms": body["timing_ms"], "actions_shape": [len(body["actions"]), len(body["actions"][0])]}


def run_all(
    *,
    weights_repo: str = C.DEFAULT_DEMO_WEIGHTS_REPO,
    stage_dir: str = "/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/longwam-base-p150",
    hf_repo: str = "changh95/longwam-base-p150",
    demo_dir: str = "/tmp/opt_longwam_chip3/demo_work",
    episodes_per_task: int = 2,
    push: bool = True,
    mm_fidelity: int = 2,
    att_fidelity: int = 2,
) -> Dict:
    out_root = Path(stage_dir)
    demo_work_dir = Path(demo_dir)
    if demo_work_dir.exists():
        shutil.rmtree(demo_work_dir)
    demo_work_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[longwam] Loading {weights_repo} onto Blackhole "
        f"(mm_fid={mm_fidelity}, att_fid={att_fidelity})...",
        flush=True,
    )
    model = LongWAMMegakernel.from_pretrained(
        weights_repo,
        device_id=0,
        dispatch=os.environ.get("PI05_DISPATCH", "tensix"),
        num_steps=C.DEFAULT_NUM_STEPS,
        imagine_steps=C.DEFAULT_IMAGINE_STEPS,
        mm_fidelity=mm_fidelity,
        att_fidelity=att_fidelity,
        warmup=True,
    )
    try:
        print(f"[longwam] Warmed up! info={json.dumps(model.info(), indent=2)}", flush=True)

        # Pre-encode all 10 LIBERO-Spatial task instructions once with UMT5-XXL on host CPU, then unload UMT5!
        from libero.libero import benchmark

        suite = benchmark.get_benchmark_dict()["libero_spatial"]()
        sample_instr = ""
        for tid in range(10):
            instr = str(suite.get_task(tid).language)
            if tid == 0:
                sample_instr = instr
            model.text_cache.encode_task(instr)
        model.text_cache.unload_encoder()
        print("[longwam] Pre-encoded & cached all 10 LIBERO-Spatial UMT5 instructions (unloaded UMT5).", flush=True)

        # 1. Measure per-stage & full preset replay latencies across runtime step counts (ZERO recompile/recapture!)
        stage_latencies: Dict[str, Tuple[float, float, float]] = {}
        for tr in ("vae", "clean", "imagine", "action"):
            med, p10, p90 = model.benchmark_replay(
                num_steps=10, imagine_steps=4, trace_name=tr, n_warmup=3, n_iters=12
            )
            stage_latencies[tr] = (med, p10, p90)
            print(f"[stage] {tr:10s}: median={med:7.2f} ms  p10={p10:7.2f} ms  p90={p90:7.2f} ms", flush=True)

        preset_specs = [
            ("idm_v4_a1", 4, 1),
            ("idm_v4_a4", 4, 4),
            ("idm_v4_a10", 4, 10),
            ("idm_v2_a4", 2, 4),
            ("idm_v0_a10", 0, 10),
        ]
        preset_latencies: List[Tuple[str, float, float, float]] = []
        for pname, im_s, act_s in preset_specs:
            med, p10, p90 = model.benchmark_replay(
                num_steps=act_s, imagine_steps=im_s, trace_name="full", n_warmup=3, n_iters=10
            )
            preset_latencies.append((pname, med, p10, p90))
            print(f"[preset] {pname:12s}: median={med:7.2f} ms  p10={p10:7.2f} ms  p90={p90:7.2f} ms", flush=True)

        # Smoke-test standalone FastAPI server endpoints on live model
        srv_smoke = _smoke_test_fastapi(model, sample_instr)
        print(f"[server] FastAPI smoke check PASS: {json.dumps(srv_smoke)}", flush=True)

        # Restore default IDM schedule (imagine_steps=4, num_steps=10) for LIBERO-Spatial closed-loop evaluation
        model.reconfigure_runtime(num_steps=C.DEFAULT_NUM_STEPS, imagine_steps=C.DEFAULT_IMAGINE_STEPS)

        # 2. Closed-loop LIBERO-Spatial MuJoCo evaluation (all 10 tasks x episodes_per_task = 20 episodes!)
        e2e_ms_all: List[float] = []
        dev_ms_all: List[float] = []
        pre_ms_all: List[float] = []
        up_ms_all: List[float] = []

        def predict_chunk_fn(obs: Dict) -> Tuple[np.ndarray, float]:
            pred = model.predict(
                images=[obs["agentview_rgb"], obs["wrist_rgb"]],
                instruction=obs["instruction"],
                state=obs["state"],
                seed=C.DEFAULT_INFERENCE_SEED,
                step_stride=C.N_ACTION_STEPS,
            )
            e2e_ms_all.append(float(pred.total_ms))
            dev_ms_all.append(float(pred.device_ms))
            pre_ms_all.append(float(pred.preprocess_ms))
            up_ms_all.append(float(pred.upload_ms))
            return pred.actions, pred.device_ms

        backend_stamp = (
            f"Blackhole 4-stage persistent ttnn.generic_op megakernel "
            f"(LW_VAE_ENC + LW_CLEAN_PREFILL + LW_VIDEO_IMAGINE + LW_ACTION_LOOP, "
            f"1 sealed Metal trace, grid={model.grid_x}x{model.grid_y}, "
            f"fid={mm_fidelity}/{att_fidelity}, digest={model.kernel_digest})"
        )
        manifest = run_libero_spatial_closed_loop_demo(
            model_slug="longwam",
            model_display="Long-WAM (IDM)",
            weights_repo=weights_repo,
            backend_stamp=backend_stamp,
            predict_chunk_fn=predict_chunk_fn,
            output_demo_dir=demo_work_dir,
            task_ids=tuple(range(10)),
            episodes_per_task=episodes_per_task,
            n_action_steps=C.N_ACTION_STEPS,
            max_steps=220,
            record_task_ids=(0, 3, 5, 7),
            seed=1000,
            fps=20,
            reset_fn=model.reset,
        )
        e2e_arr = np.asarray(e2e_ms_all, dtype=np.float64)
        dev_arr = np.asarray(dev_ms_all, dtype=np.float64)
        pre_arr = np.asarray(pre_ms_all, dtype=np.float64)
        up_arr = np.asarray(up_ms_all, dtype=np.float64)
        manifest["device_ms_median"] = round(float(np.median(dev_arr)), 2) if len(dev_arr) else 0.0
        manifest["device_ms_p10"] = round(float(np.percentile(dev_arr, 10)), 2) if len(dev_arr) else 0.0
        manifest["device_ms_p90"] = round(float(np.percentile(dev_arr, 90)), 2) if len(dev_arr) else 0.0
        manifest["e2e_ms_median"] = round(float(np.median(e2e_arr)), 2) if len(e2e_arr) else 0.0
        manifest["e2e_ms_p10"] = round(float(np.percentile(e2e_arr, 10)), 2) if len(e2e_arr) else 0.0
        manifest["e2e_ms_p90"] = round(float(np.percentile(e2e_arr, 90)), 2) if len(e2e_arr) else 0.0
        manifest["preprocess_ms_median"] = round(float(np.median(pre_arr)), 2) if len(pre_arr) else 0.0
        manifest["upload_ms_median"] = round(float(np.median(up_arr)), 2) if len(up_arr) else 0.0
        print(
            f"[libero_spatial] DONE: {manifest['n_success']}/{manifest['n_episodes']} "
            f"({manifest['success_rate_pct']}%, CI95={manifest['wilson_ci95_pct']}) "
            f"device_ms={manifest['device_ms_median']} ms (p10={manifest['device_ms_p10']}, p90={manifest['device_ms_p90']}) "
            f"e2e_ms={manifest['e2e_ms_median']} ms (p10={manifest['e2e_ms_p10']}, p90={manifest['e2e_ms_p90']}) "
            f"[pre={manifest['preprocess_ms_median']} ms, up={manifest['upload_ms_median']} ms]",
            flush=True,
        )

        # 3. Assemble & optionally push Hugging Face package to changh95/longwam-base-p150
        lw_pkg_dir = Path(__file__).resolve().parent
        common_py = lw_pkg_dir.parent / "common.py"
        sv, sc, si, sa = (
            stage_latencies["vae"][0],
            stage_latencies["clean"][0],
            stage_latencies["imagine"][0],
            stage_latencies["action"][0],
        )
        spec = HFPackageSpec(
            hf_repo=hf_repo,
            model_name="longwam-base-p150",
            model_display="Long-WAM (IDM)",
            model_family_tag="wam",
            base_weights_repo=C.DEFAULT_BASE_WEIGHTS_REPO,
            demo_weights_repo=weights_repo,
            license_name="apache-2.0",
            paper_arxiv="2603.16666",
            stages_summary=[
                (
                    "Stage 1 (`LW_VAE_ENC`)",
                    f"Exact 3D Causal `T=13` Wan2.2 VAE Encoder (48-tick history at stride 4 -> 4 clean latent frames, `3x3x3` causal Conv3d + `3x1x1` temporal stride-2 downsampler + `AvgDown3D` + 4-frame 392-tok MidBlock SDPA, 8-bank `bfloat8_b`/`bfloat16` arenas) + algebraically folded `quant_conv` + `(mu-mean)/std` + `patch_embedding` -> 392 clean tokens (`{sv:.2f} ms`, PCC `1.0000`).",
                ),
                (
                    "Stage 2 (`LW_CLEAN_PREFILL`)",
                    f"On-device Proprio Encoder (`8->4096`) + Video/Action `text_embedder` + 30L Video & Action Cross-Attn K/V prefill + exact causal-prefix 30L Wan2.2-5B Video DiT on 4 clean frames (`392 tokens`, `M_T=13` via 2-row packing on `y=0..6`, 8-bank `bfloat8_b`, EO half-split 3D RoPE, exact block-causal mask, Case B FFN.2 `K_t=448`; `{sc:.2f} ms`, PCC `0.9993–1.0000`).",
                ),
                (
                    "Stage 3 (`LW_VIDEO_IMAGINE`)",
                    f"Shares the exact same 4.61 GB 30L Video DiT arena: runtime `imagine_steps` (`0..8`, default `4`) Euler denoising loop on 2 future latent frames (`196 tokens`, `M_T=7`, `(dy,dx,c)`-aligned `patch_embedding`/`proj_out`) + final `imagine_sigma=0.9` KV cache pass populating `K_v_all/V_v_all` slots `13..19` (`{si:.2f} ms`, PCC `0.9986–0.99999`).",
                ),
                (
                    "Stage 4 (`LW_ACTION_LOOP`)",
                    f"30L Long-WAM ActionExpert (`D=1024`, `FFN=4096`, `24h x 128`, `action_horizon=80 -> M_T=3` tiles, 100% permanent L1-resident fp32 residual `CB_XRES`, unified 1088 KB L1 arena, 23-tile mixed self-attn over 588 video + 80 action tokens, 8-bank `bfloat8_b`) x runtime `num_steps` (`1..16`, default `10`) Euler steps via fixed-address `CTRL_BUF` (`{sa:.2f} ms` at `N=10`, PCC `0.9998`).",
                ),
            ],
            compiled_params=[
                ("worker_grid", "TT_MK_DISPATCH / PI05_DISPATCH", "`11x10` (tensix scalable) or `12x10` (eth)", "11x10"),
                ("num_cameras", "LongWAMCompiledPreset.num_cameras", "2 (`image`, `image2`, 224x224 -> 224x448)", "2"),
                ("vae_in_frames", "PAST_OBS_STEPS / VIDEO_STRIDE + 1", "13 RGB frames -> 4 clean latent frames (392 tok)", "13"),
                ("future_tokens", "LongWAMCompiledPreset.future_tokens", "2 future latent frames (196 tok, `M_T=7`)", "196"),
                ("context_bucket", "LongWAMCompiledPreset.context_bucket", "160 (128 UMT5 text + 1 proprio = 129 valid)", "160"),
                ("action_horizon", "LongWAMCompiledPreset.action_horizon", "80 action tokens (`M_T=3` tiles)", "80"),
                ("mm_fidelity", "LW_MM_FID", "HiFi2 (2) / HiFi3 (3)", str(mm_fidelity)),
                ("att_fidelity", "LW_ATT_FID", "HiFi2 (2) / HiFi3 (3)", str(att_fidelity)),
            ],
            runtime_params=[
                ("num_steps", "LongWAMRuntimeRequest.num_steps / CTRL_BUF", "`1..16` (ZERO recompile / ZERO recapture)", "10"),
                ("imagine_steps", "LongWAMRuntimeRequest.imagine_steps / CTRL_BUF", "`0..8` (ZERO recompile / ZERO recapture)", "4"),
                ("imagine_sigma", "LongWAMRuntimeRequest.imagine_sigma", "`(0, 1]`", "0.9"),
                ("flow_shift", "LongWAMRuntimeRequest.flow_shift", "`> 0` (non-uniform Euler deltas)", "5.0"),
                ("seed", "POST /predict (seed)", "int (deterministic future & action noise)", "1"),
                ("images / state / prompt", "POST /predict (images, state, prompt)", "2 RGB frames + 8-dim state + task string (UMT5 cached on host)", "required"),
            ],
            preset_latencies=preset_latencies,
            kernel_digest=model.kernel_digest,
            demo_manifest=manifest,
            code_sources=[
                (lw_pkg_dir / "lw_common.hpp", "tt_lerobot/megakernel/longwam/lw_common.hpp"),
                (lw_pkg_dir / "mk_vae", "tt_lerobot/megakernel/longwam/mk_vae"),
                (lw_pkg_dir / "mk_video", "tt_lerobot/megakernel/longwam/mk_video"),
                (lw_pkg_dir / "mk_action", "tt_lerobot/megakernel/longwam/mk_action"),
                (lw_pkg_dir / "__init__.py", "tt_lerobot/megakernel/longwam/__init__.py"),
                (lw_pkg_dir / "config.py", "tt_lerobot/megakernel/longwam/config.py"),
                (lw_pkg_dir / "preprocess.py", "tt_lerobot/megakernel/longwam/preprocess.py"),
                (lw_pkg_dir / "weights.py", "tt_lerobot/megakernel/longwam/weights.py"),
                (lw_pkg_dir / "reference.py", "tt_lerobot/megakernel/longwam/reference.py"),
                (lw_pkg_dir / "model.py", "tt_lerobot/megakernel/longwam/model.py"),
                (lw_pkg_dir / "eval_libero_and_publish.py", "tt_lerobot/megakernel/longwam/eval_libero_and_publish.py"),
                (lw_pkg_dir / "server" / "app.py", "server/app.py"),
                (lw_pkg_dir.parent / "__init__.py", "tt_lerobot/megakernel/__init__.py"),
                (common_py, "tt_lerobot/megakernel/common.py"),
            ],
            demo_dir=demo_work_dir,
            extra_tags=("world-action-model", "longwam", "wan2.2", "mot", "idm", "flow-matching", "libero"),
        )
        pkg_root = build_and_upload_hf_package(spec, stage_dir=out_root, push=push)

        summary = {
            "hf_repo": f"https://huggingface.co/{hf_repo}",
            "kernel_digest": model.kernel_digest,
            "stage_latencies_ms": {
                k: {"median_ms": v[0], "p10_ms": v[1], "p90_ms": v[2]} for k, v in stage_latencies.items()
            },
            "preset_latencies": [
                {"preset": n, "median_ms": m, "p10_ms": p10, "p90_ms": p90}
                for n, m, p10, p90 in preset_latencies
            ],
            "server_smoke": srv_smoke,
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
    parser.add_argument("--weights", default=C.DEFAULT_DEMO_WEIGHTS_REPO)
    parser.add_argument("--demo-dir", default="/tmp/opt_longwam_chip3/demo_work")
    parser.add_argument("--episodes-per-task", type=int, default=2)
    parser.add_argument("--no-push", action="store_true")
    parser.add_argument("--mm-fid", type=int, default=2)
    parser.add_argument("--att-fid", type=int, default=2)
    args = parser.parse_args()
    summary = run_all(
        weights_repo=args.weights,
        demo_dir=args.demo_dir,
        episodes_per_task=args.episodes_per_task,
        push=not args.no_push,
        mm_fidelity=args.mm_fid,
        att_fidelity=args.att_fid,
    )
    print("\n=== FINAL SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
