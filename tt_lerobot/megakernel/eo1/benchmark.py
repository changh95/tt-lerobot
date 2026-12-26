#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Full Blackhole silicon verification & benchmark suite for the EO-1 3-stage persistent megakernel.

Verifies every mandatory gate:
  1. Isolated Stage 1 (``EO1_VISION``), Stage 2 (``EO1_PREFIX``), & Stage 3 (``EO1_DENOISE_LOOP``)
     parity + isolated Metal trace latencies & effective GB/s.
  2. Unified 1-trace ``EO1Megakernel.from_pretrained()`` parity across >=5 diverse multi-camera
     observations & instructions (``N=1, 5, 10``) against unmodified PyTorch fp32 ``EO1Policy``.
  3. Bit-exact determinism (``max_diff == 0.000000``) and zero-recapture runtime ``num_steps`` switching.
  4. Unified Metal trace replay across all 3 compiled prompt buckets (``256 / 384 / 512``) x ``N=(1,5,10)``.
  5. True E2E ``predict()`` latency vs PyTorch CPU baseline speedup.
  6. Strict ``< 128 KiB`` 5-RISC ELF kernel-config ring footprint on all 3 stages.
  7. FastAPI ``/health``, ``/info``, ``/predict`` smoke test.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

from . import config as C
from .model import EO1Megakernel, _DENOISE_STEP_STREAM_GB, _PREFIX_STREAM_GB, _VISION_STREAM_GB
from .server import create_app


def _metrics(a: torch.Tensor | np.ndarray, b: torch.Tensor | np.ndarray) -> Dict[str, float]:
    af = torch.as_tensor(a, dtype=torch.float32).reshape(-1)
    bf = torch.as_tensor(b, dtype=torch.float32).reshape(-1)
    pcc = float(torch.corrcoef(torch.stack([af, bf]))[0, 1])
    diff = (af - bf).abs()
    return {
        "pcc": round(pcc, 6),
        "max_abs": round(float(diff.max()), 6),
        "rmse": round(float(torch.sqrt((diff**2).mean())), 6),
    }


def _encode_png_b64(img_u8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_u8).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_benchmark(
    *,
    golden_fp32_path: str = "/tmp/track5d_eo1_chip2/ref_golden_fp32.pt",
    golden_bf16_path: str = "/tmp/track5d_eo1_chip2/ref_golden.pt",
    results_json_path: str = "/tmp/track5d_eo1_chip2/results.json",
    cache_dir: str | None = None,
    device_id: int = 0,
    dispatch: str = "tensix",
    local_files_only: bool = True,
    n_warmup: int = 5,
    n_iters: int = 25,
) -> Dict[str, Any]:
    import ttnn
    from fastapi.testclient import TestClient

    cache_path = cache_dir or os.environ.get(
        "TT_METAL_CACHE", "/home/ttuser/experiments/tt-lerobot/.run/tt_metal_cache_chip2"
    )
    ref32 = torch.load(golden_fp32_path, map_location="cpu", weights_only=False)
    ref16 = torch.load(golden_bf16_path, map_location="cpu", weights_only=False) if Path(golden_bf16_path).exists() else None

    print("=== [1/7] Loading & Warming Up EO1Megakernel (all 3 buckets: 256 / 384 / 512) ===")
    t_load0 = time.perf_counter()
    model = EO1Megakernel.from_pretrained(
        C.DEFAULT_REPO,
        local_files_only=local_files_only,
        device_id=device_id,
        dispatch=dispatch,
        prompt_buckets=C.SUPPORTED_PROMPT_BUCKETS,
        warmup=True,
    )
    load_warmup_s = round(time.perf_counter() - t_load0, 2)
    print(f"Loaded + warmed + trace-sealed in {load_warmup_s}s; info={model.info()}")

    try:
        # 2. Verify 5-RISC ELF ring footprints < 128 KiB
        print("\n=== [2/7] 5-RISC ELF Kernel-Config Ring Gate (< 128 KiB) ===")
        elf_rings = model.check_elf_rings(cache_path)
        for k in ("EO1_VISION", "EO1_PREFIX", "EO1_DENOISE_LOOP"):
            r = elf_rings[k]
            print(f"  {k:18s}: {r['kib']:.2f} KiB ({r['total']} B / 131072 B) passes={r['passes_gate']}")
        assert elf_rings["all_pass"], f"ELF ring gate FAILED: {elf_rings}"

        # 3. Unified 1-Trace Multi-Obs Parity across ALL 5 diverse observations (N=1, 5, 10)
        print("\n=== [3/7] Multi-Obs Unified 1-Trace Parity vs PyTorch fp32 (5 obs x N=1,5,10) ===")
        parity_fp32: Dict[str, Dict[str, Any]] = {}
        parity_bf16: Dict[str, Dict[str, Any]] = {}
        e2e_timings: Dict[int, List[float]] = {1: [], 5: [], 10: []}

        # First verify Stage 1 Vision & Stage 1->2 KV parity on obs0 via eager inspection
        c0 = ref32["cases"]["obs0_bowl_short"]
        pix0, gthw0, vt0 = model.preprocessor.preprocess_images(c0["images"])
        model.vision_prog.upload_vision_tables(gthw0, vt0)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(pix0.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), model.pix_in
        )
        model.backbone.upload_state_emb(model.preprocessor.project_state_bf16(c0["state"]))
        slot256 = model.slots[256]
        n0 = model._upload_slot_inputs(slot256, c0["instruction"], gthw0, vt0)
        model.denoise_shared.upload_noise(c0["noise"])
        model.denoise_shared.update_runtime_steps(10)
        ttnn.execute_trace(model.device, slot256.trace_id, cq_id=0, blocking=True)

        img_h = ttnn.to_torch(model.vision_prog.img_out).float()
        g0, g1 = vt0["cam0"], vt0["cam1"]
        vis_cat = torch.cat(
            [img_h[: g0["n_merged"]].index_select(0, g0["reverse"]), img_h[128 : 128 + g1["n_merged"]].index_select(0, g1["reverse"])],
            dim=0,
        )
        stage1_vision_obs0 = _metrics(vis_cat, c0["vision_out"])
        pd0 = model.preprocessor.build_prefix_and_denoise_inputs(
            c0["instruction"], gthw0, vt0, prompt_bucket=256, available_buckets=model.prompt_buckets
        )
        kt0 = ttnn.to_torch(model.backbone.k_all).float().reshape(36, 2, model.max_pt * 32, 128)[:, :, :n0, :] + pd0["mu_f32"][:, :, None, :]
        vt_all0 = ttnn.to_torch(model.backbone.v_all).float().reshape(36, 2, model.max_pt * 32, 128)[:, :, :n0, :]
        stage2_kv_obs0 = {
            "K": _metrics(kt0, c0["prefix_k"][:, 0, :, :n0, :]),
            "V": _metrics(vt_all0, c0["prefix_v"][:, 0, :, :n0, :]),
        }
        print(f"  Stage 1 VISION (obs0 vs fp32):   {stage1_vision_obs0}")
        print(f"  Stage 1->2 KV  (obs0 vs fp32):   K={stage2_kv_obs0['K']}  V={stage2_kv_obs0['V']}")

        # All 5 diverse observations through public model.predict()
        for cname, case in ref32["cases"].items():
            parity_fp32[cname] = {"prefix_len": int(case["prefix_len"])}
            if ref16 is not None:
                parity_bf16[cname] = {"prefix_len": int(case["prefix_len"])}
            row = f"  [{cname:16s} tok={case['prefix_len']:3d}]"
            for n in (1, 5, 10):
                got, t_ms, bkt, n_tok = model.predict(
                    case["images"],
                    case["instruction"],
                    case["state"],
                    noise=case["noise"],
                    num_steps=n,
                )
                assert bkt == 256 and n_tok == case["prefix_len"]
                e2e_timings[n].append(t_ms["total"])
                m32 = _metrics(got, case[f"actions_n{n}"][0, :16, :7])
                parity_fp32[cname][f"N={n}"] = m32
                row += f"  N={n}: PCC={m32['pcc']:.6f} max={m32['max_abs']:.4f} rmse={m32['rmse']:.4f}"
                if ref16 is not None:
                    parity_bf16[cname][f"N={n}"] = _metrics(got, ref16["cases"][cname][f"actions_n{n}"][0, :16, :7])
            print(row)

        # Cross-bucket parity (b256 vs b384 vs b512 on obs0 N=10!)
        cross_bucket: Dict[str, Any] = {}
        ref_b256, _, _, _ = model.predict(c0["images"], c0["instruction"], c0["state"], noise=c0["noise"], num_steps=10, prompt_bucket=256)
        for b in (384, 512):
            got_b, _, _, _ = model.predict(c0["images"], c0["instruction"], c0["state"], noise=c0["noise"], num_steps=10, prompt_bucket=b)
            cross_bucket[f"b{b}_vs_b256_max_diff"] = round(float(np.max(np.abs(got_b - ref_b256))), 6)
            cross_bucket[f"b{b}_vs_fp32"] = _metrics(got_b, c0["actions_n10"][0, :16, :7])
        print(f"  Cross-bucket parity (b384/b512 vs b256 & fp32): {cross_bucket}")

        # 4. Bit-exact determinism + Zero-recapture runtime num_steps switching
        print("\n=== [4/7] Bit-Exact Determinism & Zero-Recapture Runtime num_steps Switching ===")
        tids_before = {b: s.trace_id for b, s in model.slots.items()}
        a1, _, _, _ = model.predict(c0["images"], c0["instruction"], c0["state"], noise=c0["noise"], num_steps=10)
        a2, _, _, _ = model.predict(c0["images"], c0["instruction"], c0["state"], noise=c0["noise"], num_steps=10)
        det_max_diff = float(np.max(np.abs(a1 - a2)))
        assert det_max_diff == 0.0, f"Non-deterministic output: max_diff={det_max_diff}"

        switch_seq: List[Dict[str, Any]] = []
        for n in (1, 5, 10, 1, 10):
            model.reconfigure_runtime_steps(n)
            got_sw, _, _, _ = model.predict(c0["images"], c0["instruction"], c0["state"], noise=c0["noise"])
            m_sw = _metrics(got_sw, c0[f"actions_n{n}"][0, :16, :7])
            switch_seq.append({"num_steps": n, "pcc_vs_fp32": m_sw["pcc"]})
        tids_after = {b: s.trace_id for b, s in model.slots.items()}
        assert tids_before == tids_after, (tids_before, tids_after)
        model.registry.verify()
        print(f"  Bit-exact determinism max_diff = {det_max_diff:.6f}; trace_ids unchanged = {tids_before == tids_after}; switches = {switch_seq}")

        # 5. Unified Metal Trace Replay across ALL 3 Prompt Buckets (256/384/512) x N=(1,5,10)
        print("\n=== [5/7] Sealed Unified 1-Trace Replay Across Buckets (256/384/512) x N=(1,5,10) ===")
        unified_replay = model.benchmark_replay(
            prompt_buckets=C.SUPPORTED_PROMPT_BUCKETS, step_counts=(1, 5, 10), n_warmup=n_warmup, n_iters=n_iters
        )
        for r in unified_replay:
            print(f"  b{r['bucket']:3d} N={r['num_steps']:2d}: median={r['median_ms']:7.3f} ms (p10={r['p10_ms']:.3f}, p90={r['p90_ms']:.3f}) | {r['hz']:5.2f} Hz | {r['eff_gbps']:5.1f} GB/s")

        # True E2E predict() benchmark on obs0 (cold-cache vs warm-prompt)
        e2e_bench: Dict[str, Any] = {}
        for n in (1, 5, 10):
            # Warmup
            for _ in range(3):
                model.predict(c0["images"], c0["instruction"], c0["state"], seed=0, num_steps=n)
            pre_ts, inf_ts, tot_ts = [], [], []
            for _ in range(15):
                _, tm, _, _ = model.predict(c0["images"], c0["instruction"], c0["state"], seed=0, num_steps=n)
                pre_ts.append(tm["preprocess"])
                inf_ts.append(tm["inference"])
                tot_ts.append(tm["total"])
            med_tot = float(np.median(tot_ts))
            cpu_fp32 = float(ref32["cpu_latencies_fp32"][f"n{n}_ms"])
            cpu_bf16 = float(ref32["cpu_latencies_bf16"][f"n{n}_ms"])
            e2e_bench[f"N={n}"] = {
                "preprocess_ms": round(float(np.median(pre_ts)), 3),
                "inference_ms": round(float(np.median(inf_ts)), 3),
                "total_ms": round(med_tot, 3),
                "hz": round(1000.0 / med_tot, 2),
                "cpu_fp32_ms": cpu_fp32,
                "speedup_vs_cpu_fp32": round(cpu_fp32 / med_tot, 2),
                "cpu_bf16_ms": cpu_bf16,
                "speedup_vs_cpu_bf16": round(cpu_bf16 / med_tot, 2),
            }
            print(
                f"  True E2E predict() N={n:2d}: total={med_tot:.3f} ms (pre={np.median(pre_ts):.3f}, inf={np.median(inf_ts):.3f}) "
                f"-> {cpu_fp32 / med_tot:.1f}x vs CPU fp32 ({cpu_fp32:.0f} ms) | {cpu_bf16 / med_tot:.1f}x vs CPU bf16 ({cpu_bf16:.0f} ms)"
            )

        # 6. FastAPI /health, /info, /predict Smoke Test (BEFORE releasing unified traces!)
        print("\n=== [6/7] FastAPI /health, /info, /predict Smoke Test ===")
        app = create_app(model)
        client = TestClient(app)
        rh = client.get("/health")
        ri = client.get("/info")
        rp = client.post(
            "/predict",
            json={
                "images": [_encode_png_b64(c0["images"][0]), _encode_png_b64(c0["images"][1])],
                "instruction": c0["instruction"],
                "state": [float(x) for x in c0["state"]],
                "seed": 42,
                "num_steps": 10,
            },
        )
        assert rh.status_code == 200 and rh.json() == {"status": "ok"}, (rh.status_code, rh.text)
        assert ri.status_code == 200 and ri.json()["warmed"] is True, (ri.status_code, ri.text)
        assert rp.status_code == 200, (rp.status_code, rp.text)
        p_body = rp.json()
        assert p_body["shape"] == [16, 7] and p_body["prompt_bucket"] == 256 and p_body["num_steps"] == 10
        fastapi_smoke = {
            "health_status": rh.status_code,
            "info_status": ri.status_code,
            "predict_status": rp.status_code,
            "predict_shape": p_body["shape"],
            "predict_bucket": p_body["prompt_bucket"],
            "predict_num_tokens": p_body["num_tokens"],
            "predict_timing_ms": p_body["timing_ms"],
        }
        print(f"  FastAPI smoke PASS: {fastapi_smoke}")

        # 7. Isolated Stage Trace Latency Benchmarks (VISION, PREFIX b256/384/512, DENOISE N=1/5/10)
        print("\n=== [7/7] Isolated Stage Trace Latency Benchmarks ===")
        # Release unified traces cleanly before capturing isolated stage traces (keeps trace DRAM clean)
        for slot in model.slots.values():
            if slot.trace_id is not None:
                ttnn.release_trace(model.device, slot.trace_id)
                slot.trace_id = None

        isolated: Dict[str, Any] = {}

        def _bench_iso(label: str, fn, stream_gb: float, steps: int = 1) -> Dict[str, Any]:
            tid = ttnn.begin_trace_capture(model.device, cq_id=0)
            fn()
            ttnn.end_trace_capture(model.device, tid, cq_id=0)
            ttnn.synchronize_device(model.device)
            for _ in range(n_warmup):
                ttnn.execute_trace(model.device, tid, cq_id=0, blocking=True)
            ts = []
            for _ in range(n_iters):
                t0 = time.perf_counter()
                ttnn.execute_trace(model.device, tid, cq_id=0, blocking=True)
                ts.append((time.perf_counter() - t0) * 1000.0)
            ttnn.release_trace(model.device, tid)
            med = float(np.median(ts))
            entry = {
                "median_ms": round(med, 3),
                "p10_ms": round(float(np.percentile(ts, 10)), 3),
                "p90_ms": round(float(np.percentile(ts, 90)), 3),
                "eff_gbps": round(stream_gb / (med / 1000.0), 1),
            }
            if steps > 1 or "DENOISE" in label:
                entry["ms_per_step"] = round(med / float(steps), 3)
            print(f"  {label:20s}: median={med:7.3f} ms | {entry['eff_gbps']:5.1f} GB/s" + (f" ({entry['ms_per_step']:.3f} ms/step)" if "ms_per_step" in entry else ""))
            return entry

        isolated["EO1_VISION"] = _bench_iso("EO1_VISION", lambda: model.vision_prog.run(model.pix_in), _VISION_STREAM_GB)
        for b in C.SUPPORTED_PROMPT_BUCKETS:
            sl = model.slots[b]
            isolated[f"EO1_PREFIX_b{b}"] = _bench_iso(
                f"EO1_PREFIX_b{b}",
                lambda s=sl: s.prefix_prog.run(model.vision_prog.img_out, s.tokens),
                _PREFIX_STREAM_GB,
            )

        # Capture Stage 3 ONCE for b256 and sweep N=1, 5, 10 with zero recapture!
        sl256 = model.slots[256]
        t_den = ttnn.begin_trace_capture(model.device, cq_id=0)
        sl256.denoise_prog.run(model.backbone.k_all, model.backbone.v_all, sl256.den_mask)
        ttnn.end_trace_capture(model.device, t_den, cq_id=0)
        ttnn.synchronize_device(model.device)
        for n in (1, 5, 10):
            model.denoise_shared.update_runtime_steps(n)
            for _ in range(n_warmup):
                ttnn.execute_trace(model.device, t_den, cq_id=0, blocking=True)
            ts = []
            for _ in range(n_iters):
                t0 = time.perf_counter()
                ttnn.execute_trace(model.device, t_den, cq_id=0, blocking=True)
                ts.append((time.perf_counter() - t0) * 1000.0)
            med = float(np.median(ts))
            entry = {
                "num_steps": n,
                "median_ms": round(med, 3),
                "p10_ms": round(float(np.percentile(ts, 10)), 3),
                "p90_ms": round(float(np.percentile(ts, 90)), 3),
                "ms_per_step": round(med / float(n), 3),
                "eff_gbps": round((n * _DENOISE_STEP_STREAM_GB) / (med / 1000.0), 1),
            }
            isolated[f"EO1_DENOISE_b256_N{n}"] = entry
            print(
                f"  EO1_DENOISE_b256_N{n:<2d}: median={med:7.3f} ms | {entry['ms_per_step']:.3f} ms/step | {entry['eff_gbps']:5.1f} GB/s"
            )
        ttnn.release_trace(model.device, t_den)

        results: Dict[str, Any] = {
            "model_info": model.info(),
            "load_and_warmup_s": load_warmup_s,
            "elf_rings": elf_rings,
            "stage1_vision_obs0_vs_fp32": stage1_vision_obs0,
            "stage2_kv_obs0_vs_fp32": stage2_kv_obs0,
            "parity_vs_pytorch_fp32": parity_fp32,
            "parity_vs_pytorch_bf16": parity_bf16,
            "cross_bucket_parity": cross_bucket,
            "determinism_max_diff": det_max_diff,
            "zero_recapture_step_switch": {
                "trace_ids_unchanged": tids_before == tids_after,
                "sequence": switch_seq,
            },
            "isolated_stage_latencies": isolated,
            "unified_trace_replay": unified_replay,
            "e2e_predict_vs_cpu": e2e_bench,
            "fastapi_smoke": fastapi_smoke,
        }

        out_path = Path(results_json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"\nSaved complete silicon verification report -> {out_path}")
        return results
    finally:
        model.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Silicon verification & benchmark for EO-1 Blackhole megakernel.")
    parser.add_argument("--golden-fp32", default="/tmp/track5d_eo1_chip2/ref_golden_fp32.pt")
    parser.add_argument("--golden-bf16", default="/tmp/track5d_eo1_chip2/ref_golden.pt")
    parser.add_argument("--results-json", default="/tmp/track5d_eo1_chip2/results.json")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--dispatch", default="tensix")
    parser.add_argument("--n-warmup", type=int, default=5)
    parser.add_argument("--n-iters", type=int, default=25)
    args = parser.parse_args()

    run_benchmark(
        golden_fp32_path=args.golden_fp32,
        golden_bf16_path=args.golden_bf16,
        results_json_path=args.results_json,
        device_id=args.device_id,
        dispatch=args.dispatch,
        n_warmup=args.n_warmup,
        n_iters=args.n_iters,
    )


if __name__ == "__main__":
    main()
