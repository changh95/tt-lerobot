#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Full silicon verification, multi-obs parity, isolated stage & preset replay benchmark, ELF gate, & FastAPI smoke for Wall-OSS-0.5."""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image

from . import config as C
from .model import WallOSS05Megakernel
from .server import create_app


def _encode_png_b64(img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _metrics(got: torch.Tensor, ref: torch.Tensor) -> Dict[str, Any]:
    g = got.float().flatten()
    r = ref.float().flatten()
    pcc = float(torch.corrcoef(torch.stack([g, r]))[0, 1].item())
    diff = (g - r).abs()
    return {
        "pcc": round(pcc, 6),
        "max_abs": round(float(diff.max().item()), 5),
        "rmse": round(float(torch.sqrt((diff ** 2).mean()).item()), 6),
        "passes_0998": bool(pcc >= 0.998),
    }


def run_full_verification(
    *,
    ref_path: str = "/tmp/track5e_wall_oss_05_chip1/ref_golden.pt",
    out_json: str = "/tmp/track5e_wall_oss_05_chip1/results.json",
    cache_dir: str = "/home/ttuser/experiments/tt-lerobot/.run/tt_metal_cache_chip1",
    device_id: int = 0,
    dispatch: str = "tensix",
    vis_mm_fidelity: int = 0,
    mm_fidelity: int = 2,
    expert_mm_fidelity: int = 2,
    att_fidelity: int = 2,
) -> Dict[str, Any]:
    import ttnn
    from fastapi.testclient import TestClient

    saved = torch.load(ref_path, weights_only=False)
    cpu_times = saved["cpu_times"]
    cpu_med = {
        "vision_ms": round(float(np.median([x["vision_ms"] for x in cpu_times])), 2),
        "prefix_ms": round(float(np.median([x["prefix_ms"] for x in cpu_times])), 2),
        "expert_n10_ms": round(float(np.median([x["expert_n10_ms"] for x in cpu_times])), 2),
        "total_ms": round(float(np.median([x["total_ms"] for x in cpu_times])), 2),
    }

    results: Dict[str, Any] = {
        "dispatch": dispatch,
        "cpu_baseline_ms": cpu_med,
        "stage_parity": {},
        "e2e_parity": {},
        "determinism": {},
        "stage_latencies_ms": {},
        "preset_matrix": [],
        "e2e_predict_ms": {},
        "speedup_vs_cpu": {},
        "elf_rings": {},
        "fastapi_smoke": {},
    }

    with WallOSS05Megakernel(
        device_id=device_id,
        dispatch=dispatch,
        local_files_only=True,
        vis_mm_fidelity=vis_mm_fidelity,
        mm_fidelity=mm_fidelity,
        expert_mm_fidelity=expert_mm_fidelity,
        att_fidelity=att_fidelity,
    ) as model:
        results["kernel_digest"] = model.kernel_digest
        results["info"] = model.info()

        # 1. Stage 1 (Vision) & Stage 2 (Prefix KV) isolated parity on case 0
        c0 = saved["cases"]["pick_cup"]
        pix_h = model.preprocessor.preprocess_images_to_patches(c0["images"])
        tok_i32, pmask, act_rope, bkt, n_pre = model.preprocessor.build_prefix_inputs(
            c0["task"], c0["state"], available_buckets=model.prompt_buckets
        )
        slot0 = model.slots[bkt]
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(pix_h.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), model.pix_in)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(tok_i32, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), slot0.tokens)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(pmask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), slot0.exp_mask)
        model.expert_shared.upload_act_rope(act_rope, n_pre)
        model.expert_shared.update_runtime(10, dof_mask=c0["dof_mask"])
        model.expert_shared.upload_noise(c0["noise"])
        ttnn.execute_trace(model.device, slot0.trace_id, cq_id=0, blocking=True)

        # Check Stage 1 Vision output
        got_win = ttnn.to_torch(model.vision_prog.img_out).float()
        rev = C.build_vision_geometry()["reverse"]
        got_vis = torch.cat([got_win[:256][rev], got_win[256:][rev]], dim=0)
        results["stage_parity"]["W05_VISION"] = _metrics(got_vis, c0["vision_out"])
        print(f"[Stage 1 W05_VISION] {results['stage_parity']['W05_VISION']}", flush=True)

        # Check Stage 2 Prefix KV (E2E) across layers 0, 17, 35
        k_dev = ttnn.to_torch(model.prefix_shared.k_all).float().reshape(C.L_KV_LAYERS, C.L_HKV, model.max_pt * C.TILE, C.L_HD_RAW)
        v_dev = ttnn.to_torch(model.prefix_shared.v_all).float().reshape(C.L_KV_LAYERS, C.L_HKV, model.max_pt * C.TILE, C.L_HD_RAW)
        kv_par = {}
        for l in (0, 17, 35):
            rk, rv = c0["prefix_kv_sample"][l]
            kv_par[f"L{l}_K"] = _metrics(k_dev[l, :, :n_pre, :], rk)
            kv_par[f"L{l}_V"] = _metrics(v_dev[l, :, :n_pre, :], rv)
        results["stage_parity"]["W05_PREFIX_KV_E2E"] = kv_par
        print(f"[Stage 2 W05_PREFIX KV (E2E)] {kv_par}", flush=True)

        # Check Stage 2 Prefix KV isolated (exact golden Vision injected!)
        win_idx = C.build_vision_geometry()["window_index"]
        gold_win = torch.cat([c0["vision_out"][:256][win_idx], c0["vision_out"][256:][win_idx]], dim=0).to(torch.bfloat16).contiguous()
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(gold_win, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT), model.vision_prog.img_out)
        k_iso, v_iso = slot0.prefix_prog.run(model.vision_prog.img_out, slot0.tokens)
        ttnn.synchronize_device(model.device)
        k_id = ttnn.to_torch(k_iso).float().reshape(C.L_KV_LAYERS, C.L_HKV, model.max_pt * C.TILE, C.L_HD_RAW)
        v_id = ttnn.to_torch(v_iso).float().reshape(C.L_KV_LAYERS, C.L_HKV, model.max_pt * C.TILE, C.L_HD_RAW)
        kv_iso = {}
        for l in (0, 17, 35):
            rk, rv = c0["prefix_kv_sample"][l]
            kv_iso[f"L{l}_K"] = _metrics(k_id[l, :, :n_pre, :], rk)
            kv_iso[f"L{l}_V"] = _metrics(v_id[l, :, :n_pre, :], rv)
        results["stage_parity"]["W05_PREFIX_KV_ISOLATED"] = kv_iso
        print(f"[Stage 2 W05_PREFIX KV (Isolated)] {kv_iso}", flush=True)

        # Check Stage 3 Expert isolated (exact golden 36L KV injected!)
        if "prefix_kv_all" in c0:
            kb = torch.zeros(C.L_KV_LAYERS, C.L_HKV, model.max_pt * C.TILE, C.L_HD_RAW, dtype=torch.bfloat16)
            vb = torch.zeros(C.L_KV_LAYERS, C.L_HKV, model.max_pt * C.TILE, C.L_HD_RAW, dtype=torch.bfloat16)
            for l in range(C.L_KV_LAYERS):
                rk_l, rv_l = c0["prefix_kv_all"][l]
                kb[l, :, :n_pre, :] = rk_l.to(torch.bfloat16)
                vb[l, :, :n_pre, :] = rv_l.to(torch.bfloat16)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(kb.reshape(-1, C.L_HD_RAW), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT), model.prefix_shared.k_all)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(vb.reshape(-1, C.L_HD_RAW), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT), model.prefix_shared.v_all)
            exp_iso = {}
            for n_steps in (1, 5, 10):
                model.expert_shared.update_runtime(n_steps, dof_mask=c0["dof_mask"])
                model.expert_shared.upload_noise(c0["noise"])
                out_e = slot0.expert_prog.run(model.prefix_shared.k_all, model.prefix_shared.v_all, slot0.exp_mask)
                ttnn.synchronize_device(model.device)
                ns_e = ttnn.to_torch(out_e).float()[: C.E_CHUNK_SIZE, : C.E_ACTION_DIM]
                au_e = model.preprocessor.unnormalize_actions(ns_e)
                exp_iso[f"n{n_steps}"] = _metrics(torch.from_numpy(au_e), c0["actions_unnorm"][n_steps])
            results["stage_parity"]["W05_EXPERT_ISOLATED"] = exp_iso
            print(f"[Stage 3 W05_EXPERT (Isolated)] {exp_iso}", flush=True)

        # 2. Multi-obs E2E parity across ALL 5 diverse observations x N = (1, 5, 10) (ZERO trace recapture!)
        for cname, c in saved["cases"].items():
            results["e2e_parity"][cname] = {}
            for n_steps in (1, 5, 10):
                act_unnorm, _, bkt_i, n_pre_i = model.predict(
                    c["images"],
                    c["task"],
                    c["state"],
                    dof_mask=c["dof_mask"],
                    noise=c["noise"],
                    num_steps=n_steps,
                )
                m_unnorm = _metrics(torch.from_numpy(act_unnorm), c["actions_unnorm"][n_steps])
                results["e2e_parity"][cname][f"n{n_steps}"] = {
                    "bucket": int(bkt_i),
                    "prefix_len": int(n_pre_i),
                    **m_unnorm,
                }
                print(
                    f"[E2E parity] {cname:14s} (b{bkt_i}, P={n_pre_i}, N={n_steps:2d}): "
                    f"PCC={m_unnorm['pcc']:.6f}  max_abs={m_unnorm['max_abs']:.5f}  rmse={m_unnorm['rmse']:.6f}",
                    flush=True,
                )

        # Verify b768 bucket parity as well (zero-recapture bucket switching!)
        act_b768, _, bkt_768, n_pre_768 = model.predict(
            c0["images"], c0["task"], c0["state"], dof_mask=c0["dof_mask"], noise=c0["noise"], num_steps=10, prompt_bucket=768
        )
        m_b768 = _metrics(torch.from_numpy(act_b768), c0["actions_unnorm"][10])
        results["e2e_parity"]["pick_cup_b768"] = {"bucket": int(bkt_768), "prefix_len": int(n_pre_768), **m_b768}
        print(f"[E2E parity b768] pick_cup (b{bkt_768}, P={n_pre_768}, N=10): PCC={m_b768['pcc']:.6f}", flush=True)

        # 3. Bit-exact determinism check (back-to-back calls + runtime step switching)
        for cname in ("pick_cup", "stack_blocks"):
            c = saved["cases"][cname]
            a1, _, _, _ = model.predict(c["images"], c["task"], c["state"], seed=c["seed"], num_steps=10)
            a2, _, _, _ = model.predict(c["images"], c["task"], c["state"], seed=c["seed"], num_steps=10)
            max_diff = float(np.max(np.abs(a1 - a2)))
            results["determinism"][cname] = {"bit_exact": bool(max_diff == 0.0), "max_diff": max_diff}
            print(f"[Determinism] {cname:14s}: bit_exact={max_diff == 0.0} (max_diff={max_diff:.6f})", flush=True)

        # 4. Isolated per-stage Metal trace latencies
        def _trace_ms(fn, n_warm=3, n_it=20):
            tid = ttnn.begin_trace_capture(model.device, cq_id=0)
            fn()
            ttnn.end_trace_capture(model.device, tid, cq_id=0)
            ttnn.synchronize_device(model.device)
            for _ in range(n_warm):
                ttnn.execute_trace(model.device, tid, cq_id=0, blocking=True)
            ts = []
            for _ in range(n_it):
                t0 = time.perf_counter()
                ttnn.execute_trace(model.device, tid, cq_id=0, blocking=True)
                ts.append((time.perf_counter() - t0) * 1000.0)
            ttnn.release_trace(model.device, tid)
            return round(float(np.median(ts)), 3)

        stage_ms: Dict[str, Any] = {
            "vision": _trace_ms(lambda: model.vision_prog.run(model.pix_in)),
            "prefix": {},
            "expert": {},
            "expert_eff_gbps": {},
        }
        for b in model.prompt_buckets:
            sl = model.slots[b]
            stage_ms["prefix"][f"b{b}"] = _trace_ms(lambda sl=sl: sl.prefix_prog.run(model.vision_prog.img_out, sl.tokens))
            tid_e = ttnn.begin_trace_capture(model.device, cq_id=0)
            sl.expert_prog.run(model.prefix_shared.k_all, model.prefix_shared.v_all, sl.exp_mask)
            ttnn.end_trace_capture(model.device, tid_e, cq_id=0)
            ttnn.synchronize_device(model.device)
            stage_ms["expert"][f"b{b}"] = {}
            stage_ms["expert_eff_gbps"][f"b{b}"] = {}
            for n in (1, 5, 10):
                model.expert_shared.update_runtime(n)
                for _ in range(3):
                    ttnn.execute_trace(model.device, tid_e, cq_id=0, blocking=True)
                ts = []
                for _ in range(20):
                    t0 = time.perf_counter()
                    ttnn.execute_trace(model.device, tid_e, cq_id=0, blocking=True)
                    ts.append((time.perf_counter() - t0) * 1000.0)
                med = float(np.median(ts))
                stage_ms["expert"][f"b{b}"][f"n{n}"] = round(med, 3)
                stage_ms["expert_eff_gbps"][f"b{b}"][f"n{n}"] = round((n * 0.436) / (med / 1000.0), 1)
            ttnn.release_trace(model.device, tid_e)
        results["stage_latencies_ms"] = stage_ms
        print(f"[Stage traces ms] {stage_ms}", flush=True)

        # 5. Unified preset replay matrix (ZERO trace recapture!)
        results["preset_matrix"] = model.benchmark_replay(
            prompt_buckets=model.prompt_buckets, step_counts=(1, 5, 10), n_warmup=5, n_iters=25
        )
        for row in results["preset_matrix"]:
            print(
                f"[Preset b{row['bucket']} N={row['num_steps']:2d}] median={row['median_ms']:6.2f} ms "
                f"(p10={row['p10_ms']:.2f} p90={row['p90_ms']:.2f}) | eff_BW={row['eff_gbps']:.1f} GB/s",
                flush=True,
            )

        # 6. True E2E predict() latency
        pre_l, inf_l, tot_l = [], [], []
        for _ in range(3):
            model.predict(c0["images"], c0["task"], c0["state"], seed=0, num_steps=10)
        for _ in range(20):
            _, tm, _, _ = model.predict(c0["images"], c0["task"], c0["state"], seed=0, num_steps=10)
            pre_l.append(tm["preprocess"])
            inf_l.append(tm["inference"])
            tot_l.append(tm["total"])
        e2e_med = round(float(np.median(tot_l)), 3)
        results["e2e_predict_ms"] = {
            "preprocess_median_ms": round(float(np.median(pre_l)), 3),
            "inference_median_ms": round(float(np.median(inf_l)), 3),
            "total_median_ms": e2e_med,
        }
        trace_b704_n10 = next(r["median_ms"] for r in results["preset_matrix"] if r["bucket"] == 704 and r["num_steps"] == 10)
        results["speedup_vs_cpu"] = {
            "trace_replay_b704_n10_x": round(cpu_med["total_ms"] / trace_b704_n10, 1),
            "e2e_predict_n10_x": round(cpu_med["total_ms"] / e2e_med, 1),
        }
        print(f"[E2E predict() ms] {results['e2e_predict_ms']} | speedup={results['speedup_vs_cpu']}", flush=True)

        # 7. FastAPI smoke test
        app = create_app(model)
        client = TestClient(app)
        r_h = client.get("/health")
        r_i = client.get("/info")
        imgs_b64 = [_encode_png_b64(im) for im in c0["images"]]
        r_p10 = client.post("/predict", json={"images": imgs_b64, "instruction": c0["task"], "state": c0["state"].tolist(), "seed": c0["seed"], "num_steps": 10})
        r_p5 = client.post("/predict", json={"images": imgs_b64, "instruction": c0["task"], "state": c0["state"].tolist(), "seed": c0["seed"], "num_steps": 5})
        r_bad = client.post("/predict", json={"images": [imgs_b64[0]], "instruction": c0["task"]})
        results["fastapi_smoke"] = {
            "health_status": r_h.status_code,
            "info_status": r_i.status_code,
            "predict_n10_status": r_p10.status_code,
            "predict_n10_shape": r_p10.json().get("shape"),
            "predict_n10_timing_ms": r_p10.json().get("timing_ms"),
            "predict_n5_status": r_p5.status_code,
            "predict_n5_steps": r_p5.json().get("num_steps"),
            "bad_cam_refusal_status": r_bad.status_code,
        }
        print(f"[FastAPI smoke] {results['fastapi_smoke']}", flush=True)

        # 8. 5-RISC ELF ring footprints (< 128 KiB gate for ALL 3 stages!)
        results["elf_rings"] = model.check_elf_rings(cache_dir)
        print(f"[ELF rings] {results['elf_rings']}", flush=True)

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(results, indent=2))
    print(f"[Done] Saved full verification results to {out_json}", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", default="/tmp/track5e_wall_oss_05_chip1/ref_golden.pt")
    parser.add_argument("--out", default="/tmp/track5e_wall_oss_05_chip1/results.json")
    parser.add_argument("--cache-dir", default="/home/ttuser/experiments/tt-lerobot/.run/tt_metal_cache_chip1")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--dispatch", default="tensix")
    args = parser.parse_args()
    run_full_verification(
        ref_path=args.ref, out_json=args.out, cache_dir=args.cache_dir, device_id=args.device_id, dispatch=args.dispatch
    )
