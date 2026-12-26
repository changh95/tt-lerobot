# SPDX-License-Identifier: Apache-2.0
"""Full Blackhole silicon verification & benchmark suite for ``lingbot_vla_v2``.

Verifies every mandatory quality gate on silicon:
  1. 5-RISC ELF ring footprint ``< 128 KiB`` for all 3 stages (``lv_*``, ``lp_*``, ``le_*``).
  2. Multi-observation parity (``>= 5`` diverse 3-camera obs x ``N = 1, 5, 10``) vs PyTorch fp32
     golden reference (``PCC >= 0.998``) + Stage 1 Vision & Stage 2 Prefix KV parity.
  3. ``0.000000`` bit-exact determinism across repeated unified Metal trace replays.
  4. Zero-recapture runtime ``num_steps`` switching (``1 -> 5 -> 10 -> 1``).
  5. Isolated stage latencies & effective DRAM GB/s + unified 1-trace replay across buckets
     ``320 / 384 / 512``.
  6. True end-to-end ``predict()`` latency breakdown vs PyTorch CPU baseline speedup.
  7. In-process FastAPI ``/health``, ``/info``, ``/predict`` smoke test.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

from tt_lerobot.megakernel.common import L1_RING_GATE_BYTES
from . import config as C
from .model import DEFAULT_WEIGHTS_REPO, LingBotVLAv2Megakernel
from .server import create_app


def _pcc(a: np.ndarray | torch.Tensor, b: np.ndarray | torch.Tensor) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 1.0 if np.allclose(x, y, atol=1e-6) else 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _mae(a: np.ndarray | torch.Tensor, b: np.ndarray | torch.Tensor) -> float:
    return float(np.mean(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def _max_abs(a: np.ndarray | torch.Tensor, b: np.ndarray | torch.Tensor) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def _measure_elf_footprints(cache_root: Path) -> Dict[str, Dict[str, Any]]:
    """Inspect compiled 5-RISC ELF text+rodata+data sizes from ``TT_METAL_CACHE``."""
    stages = {
        "VISION": ("lv_ncrisc", "lv_brisc", "lv_trisc"),
        "PREFIX": ("lp_ncrisc", "lp_brisc", "lp_trisc"),
        "EXPERT": ("le_ncrisc", "le_brisc", "le_trisc"),
    }
    out: Dict[str, Dict[str, Any]] = {}
    for stage, (nc, br, tr) in stages.items():
        per_risc: Dict[str, int] = {}
        for kname, elf_names in (
            (nc, ["ncrisc.elf"]),
            (br, ["brisc.elf"]),
            (tr, ["trisc0.elf", "trisc1.elf", "trisc2.elf"]),
        ):
            dirs = sorted(
                [p for p in cache_root.rglob(f"{kname}/*") if p.is_dir()],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            found = False
            for d in dirs:
                elves = [list(d.rglob(ef)) for ef in elf_names]
                if all(elves):
                    for ef, matches in zip(elf_names, elves):
                        elf = matches[0]
                        sz_out = subprocess.check_output(["size", str(elf)], text=True).splitlines()
                        if len(sz_out) >= 2:
                            cols = sz_out[1].split()
                            # text + data (loadable L1 ring bytes)
                            per_risc[ef.replace(".elf", "")] = int(cols[0]) + int(cols[1])
                    found = True
                    break
            if not found:
                for ef in elf_names:
                    per_risc.setdefault(ef.replace(".elf", ""), -1)
        total_b = sum(v for v in per_risc.values() if v >= 0)
        out[stage] = {
            "per_risc_bytes": per_risc,
            "total_bytes": total_b,
            "total_kib": round(total_b / 1024.0, 2),
            "passes_128kib_gate": (0 < total_b < L1_RING_GATE_BYTES) and all(v > 0 for v in per_risc.values()),
        }
    return out


def _encode_png_b64(img_chw_f32: torch.Tensor) -> str:
    arr = (img_chw_f32.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    import ttnn
    from fastapi.testclient import TestClient

    ref_path = Path(args.ref_golden)
    if not ref_path.exists():
        raise FileNotFoundError(f"Golden reference not found at {ref_path}")
    ref = torch.load(str(ref_path), map_location="cpu", weights_only=False)
    records = ref["records"]

    results: Dict[str, Any] = {
        "repo": args.weights,
        "device_id": int(args.device_id),
        "dispatch": args.dispatch,
        "prompt_buckets": list(args.prompt_buckets),
    }

    mk = LingBotVLAv2Megakernel.from_pretrained(
        args.weights,
        device_id=int(args.device_id),
        dispatch=args.dispatch,
        prompt_buckets=args.prompt_buckets,
        num_steps=10,
        use_trace=True,
        warmup=True,
    )
    try:
        results["info"] = mk.info()

        # 1. ELF footprints (< 128 KiB hard gate for all 3 stages)
        cache_dir = Path(os.environ.get("TT_METAL_CACHE", "/home/ttuser/experiments/tt-lerobot/.run/tt_metal_cache_chip0"))
        elf_stats = _measure_elf_footprints(cache_dir)
        results["elf_footprints"] = elf_stats
        print("\n=== Gate 1: 5-RISC ELF Ring Footprints (< 128 KiB) ===")
        for st, d in elf_stats.items():
            print(f"  {st:8s}: {d['total_kib']:6.2f} KiB ({d['total_bytes']} B) pass={d['passes_128kib_gate']} {d['per_risc_bytes']}")

        # 2. Multi-observation parity (5 obs x N=1, 5, 10) + Stage 1/2 diagnostics on obs 0
        print("\n=== Gate 2: Multi-Observation End-to-End Parity (5 Obs x N=1, 5, 10) ===")
        parity_rows: List[Dict[str, Any]] = []
        stage_diag: Dict[str, Any] = {}
        e2e_lats: List[Dict[str, float]] = []

        for idx, rec in enumerate(records):
            imgs = [rec["raw_images"][k] for k in ("cam_high", "cam_left_wrist", "cam_right_wrist")]
            prompt = rec["prompt"]
            state = rec["raw_state"]
            noise = rec["noise"]

            for n_steps in (1, 5, 10):
                out = mk.predict(imgs, prompt, state, noise=noise, num_steps=n_steps, postprocess=True)
                gold_canon = rec[f"actions_n{n_steps}"].float().numpy()
                gold_raw = rec[f"post_n{n_steps}"].float().numpy()
                pcc_c = _pcc(out.actions_canonical, gold_canon)
                mae_c = _mae(out.actions_canonical, gold_canon)
                pcc_r = _pcc(out.actions, gold_raw)
                mae_r = _mae(out.actions, gold_raw)
                row = {
                    "obs": idx,
                    "num_steps": n_steps,
                    "bucket": out.prompt_bucket,
                    "canon_pcc": round(pcc_c, 6),
                    "canon_mae": round(mae_c, 6),
                    "raw14d_pcc": round(pcc_r, 6),
                    "raw14d_mae": round(mae_r, 6),
                    "device_ms": round(out.device_ms, 2),
                    "total_ms": round(out.total_ms, 2),
                }
                parity_rows.append(row)
                if n_steps == 10:
                    e2e_lats.append(out.timing_ms)
                print(
                    f"  Obs {idx} N={n_steps:2d} (P={out.prompt_bucket}): "
                    f"canon PCC={pcc_c:.6f} MAE={mae_c:.5f} | raw14D PCC={pcc_r:.6f} MAE={mae_r:.5f} | "
                    f"dev={out.device_ms:.2f}ms tot={out.total_ms:.2f}ms"
                )

                # Capture Stage 1 & Stage 2 intermediate parity on obs 0 after N=10 run
                if idx == 0 and n_steps == 10:
                    img_h = ttnn.to_torch(mk.vision_prog.img).float().reshape(192, C.VIS_OUT_HIDDEN)
                    img_ref = rec["vision_img_emb"].float().reshape(192, C.VIS_OUT_HIDDEN)
                    ds_pccs = []
                    for d in range(3):
                        dh = ttnn.to_torch(mk.vision_prog.deep[d]).float().reshape(192, C.VIS_OUT_HIDDEN)
                        dr = rec["vision_deepstack"][d].float().reshape(192, C.VIS_OUT_HIDDEN)
                        ds_pccs.append(round(_pcc(dh, dr), 6))
                    max_pt = mk.prefix_shared.max_pt
                    k_all_h = ttnn.to_torch(mk.prefix_shared.k_all).float().reshape(C.V_L, max_pt * 32, 8, 128)
                    v_all_h = ttnn.to_torch(mk.prefix_shared.v_all).float().reshape(C.V_L, max_pt * 32, 8, 128)
                    valid = rec["prefix_pad_masks"].bool()
                    seq = int(valid.numel())
                    k_pccs = [_pcc(k_all_h[l, :seq][valid], rec["kv_all_bf16"][l]["k"].float()[valid]) for l in range(C.V_L)]
                    v_pccs = [_pcc(v_all_h[l, :seq][valid], rec["kv_all_bf16"][l]["v"].float()[valid]) for l in range(C.V_L)]
                    stage_diag = {
                        "vision_img_pcc": round(_pcc(img_h, img_ref), 6),
                        "vision_deepstack_pccs": ds_pccs,
                        "prefix_k_pcc_min": round(min(k_pccs), 6),
                        "prefix_k_pcc_mean": round(float(np.mean(k_pccs)), 6),
                        "prefix_v_pcc_min": round(min(v_pccs), 6),
                        "prefix_v_pcc_mean": round(float(np.mean(v_pccs)), 6),
                    }
                    print(f"  Stage 1/2 obs0 diag: {stage_diag}")

        min_canon_pcc = min(r["canon_pcc"] for r in parity_rows)
        min_raw_pcc = min(r["raw14d_pcc"] for r in parity_rows)
        results["parity"] = {
            "rows": parity_rows,
            "min_canon_pcc": min_canon_pcc,
            "min_raw14d_pcc": min_raw_pcc,
            "passes_0998_gate": min_canon_pcc >= 0.998 and min_raw_pcc >= 0.998,
            "stage_diag_obs0": stage_diag,
        }

        # 3. Bit-exact determinism across repeated trace replays
        print("\n=== Gate 3: Bit-Exact Determinism Across Trace Replays ===")
        rec0 = records[0]
        imgs0 = [rec0["raw_images"][k] for k in ("cam_high", "cam_left_wrist", "cam_right_wrist")]
        ref_out = mk.predict(imgs0, rec0["prompt"], rec0["raw_state"], noise=rec0["noise"], num_steps=10)
        det_diffs = []
        for rep in range(5):
            r_out = mk.predict(imgs0, rec0["prompt"], rec0["raw_state"], noise=rec0["noise"], num_steps=10)
            det_diffs.append(_max_abs(r_out.actions_canonical, ref_out.actions_canonical))
        max_det = max(det_diffs)
        results["determinism"] = {
            "max_abs_diff_across_5_replays": max_det,
            "bit_exact": max_det == 0.0,
        }
        print(f"  Max abs diff across 5 unified trace replays: {max_det:.6f} (bit_exact={max_det == 0.0})")

        # 4. Zero-recapture runtime num_steps switching (1 -> 5 -> 10 -> 1)
        print("\n=== Gate 4: Zero-Recapture Runtime num_steps Switching (1 -> 5 -> 10 -> 1) ===")
        tids_before = dict(mk._traces)
        sw_seq = [1, 5, 10, 1]
        sw_outs = []
        for ns in sw_seq:
            sw_outs.append(mk.predict(imgs0, rec0["prompt"], rec0["raw_state"], noise=rec0["noise"], num_steps=ns))
        tids_after = dict(mk._traces)
        sw_bitexact = _max_abs(sw_outs[0].actions_canonical, sw_outs[-1].actions_canonical)
        sw_distinct = _max_abs(sw_outs[0].actions_canonical, sw_outs[2].actions_canonical)
        results["runtime_step_switching"] = {
            "sequence": sw_seq,
            "trace_ids_unchanged": tids_before == tids_after,
            "n1_return_bit_exact_diff": sw_bitexact,
            "n1_vs_n10_max_diff": round(sw_distinct, 6),
        }
        print(
            f"  trace_ids_unchanged={tids_before == tids_after}, "
            f"N=1 return diff={sw_bitexact:.6f}, N=1 vs N=10 diff={sw_distinct:.4f}"
        )

        # 5. Isolated stage latencies & unified trace replay across prompt buckets
        print("\n=== Gate 5: Isolated Stage Latencies & Unified Multi-Bucket Metal Trace Replay ===")
        stage_bench = mk.benchmark_stages(bucket=320, step_counts=(1, 5, 10), n_warmup=args.n_warmup, n_iters=args.n_iters)
        for k, v in stage_bench.items():
            print(f"  Stage {k:12s}: median={v['median_ms']:6.2f} ms (p10={v['p10_ms']:.2f}, p90={v['p90_ms']:.2f}) | {v['eff_gbps']:6.1f} GB/s")
        unified_bench = mk.benchmark_replay(
            prompt_buckets=args.prompt_buckets, step_counts=(1, 5, 10), n_warmup=args.n_warmup, n_iters=args.n_iters
        )
        for row in unified_bench:
            print(
                f"  Unified {row['key']:18s}: median={row['median_ms']:6.2f} ms "
                f"(p10={row['p10_ms']:.2f}, p90={row['p90_ms']:.2f}) | {row['hz']:5.2f} Hz"
            )
        results["stage_benchmarks"] = stage_bench
        results["unified_benchmarks"] = unified_bench

        # 6. True E2E vs PyTorch CPU baseline speedup
        print("\n=== Gate 6: True End-to-End predict() vs PyTorch CPU Baseline ===")
        cpu_n10 = [float(r["timings_ms"]["total_n10"]) for r in records]
        cpu_med = float(np.median(cpu_n10))
        # Run 10 warm E2E predict() calls on obs 0 @ N=10
        mk.reconfigure_runtime_steps(10)
        for _ in range(2):
            mk.predict(imgs0, rec0["prompt"], rec0["raw_state"], noise=rec0["noise"], num_steps=10)
        warm_e2e = [
            mk.predict(imgs0, rec0["prompt"], rec0["raw_state"], noise=rec0["noise"], num_steps=10).timing_ms
            for _ in range(10)
        ]
        e2e_summary = {
            k: round(float(np.median([x[k] for x in warm_e2e])), 2)
            for k in ("preprocess", "upload", "inference", "readback_post", "total")
        }
        speedup = round(cpu_med / e2e_summary["total"], 1) if e2e_summary["total"] > 0 else 0.0
        results["e2e_vs_cpu"] = {
            "pytorch_cpu_n10_median_ms": round(cpu_med, 1),
            "blackhole_e2e_n10_median_ms": e2e_summary,
            "speedup_x": speedup,
            "hz": round(1000.0 / e2e_summary["total"], 2),
        }
        print(
            f"  PyTorch CPU N=10 median: {cpu_med:.1f} ms | "
            f"Blackhole E2E N=10 median: {e2e_summary['total']:.2f} ms "
            f"(pre={e2e_summary['preprocess']:.2f}, up={e2e_summary['upload']:.2f}, "
            f"dev={e2e_summary['inference']:.2f}, rb={e2e_summary['readback_post']:.2f}) -> {speedup:.1f}x speedup!"
        )

        # 7. FastAPI /health, /info, /predict smoke test
        print("\n=== Gate 7: FastAPI /health, /info, /predict Smoke Test ===")
        app = create_app(model=mk)
        client = TestClient(app)
        r_health = client.get("/health")
        r_info = client.get("/info")
        b64_imgs = [_encode_png_b64(im) for im in imgs0]
        r_pred = client.post(
            "/predict",
            json={
                "images": b64_imgs,
                "state": rec0["raw_state"].tolist(),
                "instruction": rec0["prompt"],
                "noise": rec0["noise"].tolist(),
                "num_steps": 10,
                "postprocess": True,
            },
        )
        assert r_health.status_code == 200 and r_health.json()["status"] == "ok", r_health.text
        assert r_info.status_code == 200 and r_info.json()["status"] == "ok", r_info.text
        assert r_pred.status_code == 200, r_pred.text
        pred_body = r_pred.json()
        srv_pcc = _pcc(np.asarray(pred_body["actions"], dtype=np.float32), rec0["post_n10"].numpy())
        results["fastapi_smoke"] = {
            "health_status": r_health.status_code,
            "info_status": r_info.status_code,
            "predict_status": r_pred.status_code,
            "actions_shape": [len(pred_body["actions"]), len(pred_body["actions"][0])],
            "pcc_vs_golden_post_n10": round(srv_pcc, 6),
            "timing_ms": pred_body["timing_ms"],
        }
        print(f"  /health=200, /info=200, /predict=200 shape={results['fastapi_smoke']['actions_shape']} PCC={srv_pcc:.6f} timing={pred_body['timing_ms']}")

        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"\nSaved full benchmark results to {out_path}")
        return results
    finally:
        mk.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Silicon verification & benchmark for lingbot_vla_v2 Blackhole megakernel")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS_REPO)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--dispatch", default=os.environ.get("TT_MK_DISPATCH", "tensix"))
    parser.add_argument("--prompt-buckets", type=int, nargs="+", default=list(C.SUPPORTED_PROMPT_BUCKETS))
    parser.add_argument("--ref-golden", default="/tmp/track5f_lbv2_chip0/ref_golden.pt")
    parser.add_argument("--output-json", default="/tmp/track5f_lbv2_chip0/results.json")
    parser.add_argument("--n-warmup", type=int, default=3)
    parser.add_argument("--n-iters", type=int, default=15)
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
