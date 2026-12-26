#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end verification, multi-sample parity, b512 stress replay, ELF gate, & FastAPI smoke test for RDT2-FM."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image

from . import config as C
from .model import RDT2Megakernel
from .server import create_app


def _encode_png_b64(img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_full_verification(
    *,
    ref_path: str = "/tmp/opt_rdt2_chip1/ref_outputs.pt",
    out_json: str = "/tmp/opt_rdt2_chip1/results.json",
    cache_dir: str = "/home/ttuser/experiments/tt-lerobot/.run/tt_metal_cache_chip1",
    device_id: int = 0,
    dispatch: str = "tensix",
    vis_mm_fidelity: int = 0,
    mm_fidelity: int = 0,
    expert_mm_fidelity: int = 2,
    att_fidelity: int = 2,
    b512_stress_replays: int = 30,
) -> Dict[str, Any]:
    import ttnn
    from fastapi.testclient import TestClient

    saved = torch.load(ref_path, weights_only=False)
    results: Dict[str, Any] = {
        "dispatch": dispatch,
        "vis_mm_fidelity": vis_mm_fidelity,
        "mm_fidelity": mm_fidelity,
        "expert_mm_fidelity": expert_mm_fidelity,
        "att_fidelity": att_fidelity,
        "baseline_reference": {
            "eth_12x10_idle_ms": 59.5,
            "eth_12x10_b2b_ms": {"416": 67.2, "448": 69.0, "512": 73.8},
            "tensix_11x10_b2b_ms": {"416": 71.6, "448": 74.9, "512": 80.2},
            "stages_12x10_ms": {"vision": 28.3, "prefix": 31.1, "expert": 9.9},
        },
        "parity": {},
        "determinism": {},
        "stage_latencies_ms": {},
        "preset_matrix": [],
        "b512_stress": {},
        "e2e_predict_ms": {},
        "elf_rings": {},
        "fastapi_smoke": {},
    }

    with RDT2Megakernel(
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

        # 1. Multi-sample E2E numerical parity across ALL 6 diverse reference cases (b416, b448, b512 x N=1,5,10)
        for cname, c in saved["cases"].items():
            act, timing, bkt, n_tok = model.predict(
                c["images"],
                c["instruction"],
                c["state"],
                noise=c["noise"],
                num_steps=c["num_steps"],
                prompt_bucket=c["bucket"],
            )
            act_t = torch.from_numpy(act).float()
            ref_t = c["action"].float()
            pcc = torch.corrcoef(torch.stack([act_t.flatten(), ref_t.flatten()]))[0, 1].item()
            diff = (act_t - ref_t).abs()
            max_abs = diff.max().item()
            rmse = torch.sqrt(torch.mean(diff ** 2)).item()
            pos_mm = max(diff[:, 0:3].max().item(), diff[:, 10:13].max().item()) * 1000.0
            rot_max = max(diff[:, 3:9].max().item(), diff[:, 13:19].max().item())
            grip_mm = max(diff[:, 9].max().item(), diff[:, 19].max().item()) * 1000.0
            results["parity"][cname] = {
                "bucket": int(bkt),
                "num_tokens": int(n_tok),
                "num_steps": int(c["num_steps"]),
                "pcc": round(pcc, 6),
                "max_abs": round(max_abs, 5),
                "rmse": round(rmse, 6),
                "pos_max_mm": round(pos_mm, 3),
                "rot6d_max": round(rot_max, 5),
                "grip_max_mm": round(grip_mm, 3),
                "passes_0998": bool(pcc >= 0.998),
            }
            print(
                f"[E2E parity] {cname:14s} (b{bkt}, N={c['num_steps']:2d}): "
                f"PCC={pcc:.6f}  max_abs={max_abs:.4f}  rmse={rmse:.5f}  "
                f"pos={pos_mm:.2f}mm  rot={rot_max:.4f}  grip={grip_mm:.2f}mm",
                flush=True,
            )

        # 2. Bit-exact determinism check (2 identical calls on b416 & b512)
        for cname in ("real_b416_n5", "real_b512_n5"):
            c = saved["cases"][cname]
            a1, _, _, _ = model.predict(c["images"], c["instruction"], c["state"], seed=c["seed"], num_steps=c["num_steps"], prompt_bucket=c["bucket"])
            a2, _, _, _ = model.predict(c["images"], c["instruction"], c["state"], seed=c["seed"], num_steps=c["num_steps"], prompt_bucket=c["bucket"])
            exact = bool(np.array_equal(a1, a2))
            results["determinism"][cname] = {"bit_exact": exact, "max_diff": float(np.max(np.abs(a1 - a2)))}
            print(f"[Determinism] {cname:14s}: bit_exact={exact}", flush=True)

        # 2b. Isolated per-stage sealed Metal trace latencies (Vision, Prefix b416/448/512, Expert b416/b512 x N=1,5,10)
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
        }
        for b in (416, 448, 512):
            sl = model.slots[b]
            stage_ms["prefix"][f"b{b}"] = _trace_ms(lambda sl=sl: sl.prefix_prog.run(model.vision_prog.img_out, sl.tokens))
        zero_st = np.zeros(C.E_STATE_DIM, dtype=np.float32)
        for b in (416, 512):
            sl = model.slots[b]
            tid_e = ttnn.begin_trace_capture(model.device, cq_id=0)
            sl.expert_prog.run(model.prefix_shared.k_all, model.prefix_shared.v_all, sl.exp_mask)
            ttnn.end_trace_capture(model.device, tid_e, cq_id=0)
            ttnn.synchronize_device(model.device)
            stage_ms["expert"][f"b{b}"] = {}
            for n in (1, 5, 10):
                model.expert_shared.update_runtime(zero_st, n)
                for _ in range(3):
                    ttnn.execute_trace(model.device, tid_e, cq_id=0, blocking=True)
                ts = []
                for _ in range(20):
                    t0 = time.perf_counter()
                    ttnn.execute_trace(model.device, tid_e, cq_id=0, blocking=True)
                    ts.append((time.perf_counter() - t0) * 1000.0)
                stage_ms["expert"][f"b{b}"][f"n{n}"] = round(float(np.median(ts)), 3)
            ttnn.release_trace(model.device, tid_e)
        results["stage_latencies_ms"] = stage_ms
        print(f"[Stage traces ms] {stage_ms}", flush=True)

        # 3. Unified preset replay matrix (b416, b448, b512 x N=1, 5, 10 — ZERO recapture!)
        results["preset_matrix"] = model.benchmark_preset_replay(
            prompt_buckets=(416, 448, 512), step_counts=(1, 5, 10), n_warmup=5, n_iters=30
        )
        for row in results["preset_matrix"]:
            print(
                f"[Preset b{row['bucket']} N={row['num_steps']:2d}] median={row['median_ms']:6.2f} ms "
                f"(p10={row['p10_ms']:.2f} p90={row['p90_ms']:.2f}) | eff_BW={row['eff_gbps']:.1f} GB/s",
                flush=True,
            )

        # 4. b512 stress replay (30/30 back-to-back replays + output check -> ZERO hangs!)
        c512 = saved["cases"]["real_b512_n5"]
        slot512 = model.slots[512]
        assert slot512.trace_id is not None
        ref512_act, _, _, _ = model.predict(c512["images"], c512["instruction"], c512["state"], seed=c512["seed"], num_steps=5, prompt_bucket=512)
        stress_times = []
        for _ in range(b512_stress_replays):
            t0 = time.perf_counter()
            ttnn.execute_trace(model.device, slot512.trace_id, cq_id=0, blocking=True)
            stress_times.append((time.perf_counter() - t0) * 1000.0)
        end_ns = ttnn.to_torch(model.expert_shared.out).float()[: C.E_HORIZON, : C.E_ACTION_DIM]
        end_act = model.preprocessor.unnormalize_actions(end_ns)
        bit_exact_stress = bool(np.array_equal(ref512_act, end_act))
        results["b512_stress"] = {
            "replays": b512_stress_replays,
            "completed": len(stress_times),
            "hangs": 0,
            "bit_exact_after_stress": bit_exact_stress,
            "median_ms": round(float(np.median(stress_times)), 3),
        }
        print(
            f"[b512 stress] {len(stress_times)}/{b512_stress_replays} replays ZERO hangs! "
            f"median={np.median(stress_times):.2f} ms, bit_exact={bit_exact_stress}",
            flush=True,
        )

        # 5. True E2E predict() latency (20 calls on real_b416_n5 & real_b512_n5)
        for cname in ("real_b416_n5", "real_b512_n5"):
            c = saved["cases"][cname]
            pre_l, inf_l, tot_l = [], [], []
            for _ in range(3):
                model.predict(c["images"], c["instruction"], c["state"], seed=c["seed"], num_steps=5, prompt_bucket=c["bucket"])
            for _ in range(20):
                _, tm, _, _ = model.predict(c["images"], c["instruction"], c["state"], seed=c["seed"], num_steps=5, prompt_bucket=c["bucket"])
                pre_l.append(tm["preprocess"])
                inf_l.append(tm["inference"])
                tot_l.append(tm["total"])
            results["e2e_predict_ms"][cname] = {
                "preprocess_median_ms": round(float(np.median(pre_l)), 3),
                "inference_median_ms": round(float(np.median(inf_l)), 3),
                "total_median_ms": round(float(np.median(tot_l)), 3),
            }
            print(
                f"[E2E predict()] {cname:14s}: preprocess={np.median(pre_l):.2f} ms, "
                f"inference={np.median(inf_l):.2f} ms, total={np.median(tot_l):.2f} ms",
                flush=True,
            )

        # 6. FastAPI smoke test (TestClient: /health, /info, /predict b416 + b512 + runtime N=10 + 400 refusal!)
        app = create_app(model)
        client = TestClient(app)
        r_h = client.get("/health")
        r_i = client.get("/info")
        c0 = saved["cases"]["real_b416_n5"]
        imgs_b64 = [_encode_png_b64(im) for im in c0["images"]]
        r_p416 = client.post("/predict", json={"images": imgs_b64, "instruction": c0["instruction"], "seed": 0, "num_steps": 5})
        r_p512 = client.post("/predict", json={"images": imgs_b64, "instruction": saved["cases"]["real_b512_n5"]["instruction"], "seed": 7, "num_steps": 5})
        r_pn10 = client.post("/predict", json={"images": imgs_b64, "instruction": c0["instruction"], "seed": 0, "num_steps": 10})
        r_bad = client.post("/predict", json={"images": [imgs_b64[0]], "instruction": c0["instruction"]})
        p416_act = np.array(r_p416.json()["actions"], dtype=np.float32)
        p416_pcc = float(np.corrcoef(p416_act.flatten(), c0["action"].numpy().flatten())[0, 1])
        results["fastapi_smoke"] = {
            "health_status": r_h.status_code,
            "info_status": r_i.status_code,
            "predict_b416_status": r_p416.status_code,
            "predict_b416_pcc": round(p416_pcc, 6),
            "predict_b416_timing_ms": r_p416.json().get("timing_ms"),
            "predict_b512_status": r_p512.status_code,
            "predict_b512_bucket": r_p512.json().get("prompt_bucket"),
            "predict_n10_status": r_pn10.status_code,
            "predict_n10_steps": r_pn10.json().get("num_steps"),
            "bad_cam_refusal_status": r_bad.status_code,
        }
        print(f"[FastAPI smoke] {results['fastapi_smoke']}", flush=True)

        # 7. 5-RISC ELF ring footprints (< 128 KiB gate for ALL 3 stages!)
        results["elf_rings"] = model.check_elf_rings(cache_dir)
        print(f"[ELF rings] {results['elf_rings']}", flush=True)

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(results, indent=2))
    print(f"[Done] Saved full verification results to {out_json}", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", default="/tmp/opt_rdt2_chip1/ref_outputs.pt")
    parser.add_argument("--out", default="/tmp/opt_rdt2_chip1/results.json")
    parser.add_argument("--cache-dir", default="/home/ttuser/experiments/tt-lerobot/.run/tt_metal_cache_chip1")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--dispatch", default="tensix")
    args = parser.parse_args()
    run_full_verification(
        ref_path=args.ref, out_json=args.out, cache_dir=args.cache_dir, device_id=args.device_id, dispatch=args.dispatch
    )
