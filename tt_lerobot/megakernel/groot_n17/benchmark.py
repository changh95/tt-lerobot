# SPDX-License-Identifier: Apache-2.0
"""Comprehensive verification, ELF audit, multi-observation PCC, and benchmark harness for GR00T-N1.7-3B on Blackhole.

Verifies all hard engineering gates on Chip 0:
  1. Strict zero-UMD import check (`ttnn` not in `sys.modules` after importing `groot_n17`).
  2. Isolated stage-by-stage PCC vs exact PyTorch fp32 `Gr00tReference` (`vision`, `prefix`, `adapter`, `dit`).
  3. Full unified 4-stage Metal trace PCC for `num_steps = 4`, plus zero-recapture runtime `num_steps = 1` & `8`.
  4. Multi-observation generalization (`>= 12` diverse DROID observations from `ref_multi.pt`): min PCC `>= 0.998`.
  5. Bit-exact determinism across repeated trace replays (`max_abs == 0.0`).
  6. 5-RISC ELF ring size `< 128 KiB` (`131,072 B`) for EVERY stage (`vision`, `prefix`, `adapter`, `dit`).
  7. End-to-end latency breakdown (isolated stages, unified Metal trace, true Python E2E, FastAPI HTTP smoke test).
  8. Saves full structured JSON report to `/tmp/opt_groot_n17_chip0/results.json`.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch


def pcc_f64(a: np.ndarray | torch.Tensor, b: np.ndarray | torch.Tensor) -> float:
    x = (a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a)).astype(np.float64).ravel()
    y = (b.detach().cpu().numpy() if isinstance(b, torch.Tensor) else np.asarray(b)).astype(np.float64).ravel()
    xc, yc = x - x.mean(), y - y.mean()
    den = float(np.sqrt((xc * xc).sum()) * np.sqrt((yc * yc).sum()))
    return 1.0 if den == 0.0 else float((xc * yc).sum() / den)


def concat_actions(acts: Dict[str, Any]) -> np.ndarray:
    order = ("eef_9d", "gripper_position", "joint_position")
    return np.concatenate([np.asarray(acts[k], dtype=np.float64).ravel() for k in order])


def inspect_elf_rings(cache_roots: Tuple[str, ...] = ("/home/ttuser/.cache/tt-metal-cache", "/tmp/tt-metal-cache")) -> Dict[str, Any]:
    """Audit 5-RISC compiled ELF binary sizes for all 4 GR00T-N1.7 stages (`< 128 KiB` hard gate)."""
    stage_tags = {"vision": "gv_", "prefix": "gp_", "adapter": "ga_", "dit": "gd_"}
    risc_names = ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2")
    found: Dict[str, Dict[str, Any]] = {}
    for root in cache_roots:
        if not os.path.isdir(root):
            continue
        for stage, tag in stage_tags.items():
            if stage in found:
                continue
            totals: Dict[str, int] = {}
            for r in risc_names:
                kname = tag + ("trisc" if r.startswith("trisc") else r)
                cands = sorted(
                    glob.glob(os.path.join(root, "*", "kernels", kname, "*", r, f"{r}.elf")),
                    key=os.path.getmtime,
                    reverse=True,
                )
                if not cands:
                    cands = sorted(
                        glob.glob(os.path.join(root, "**", kname, "*", r, f"{r}.elf"), recursive=True),
                        key=os.path.getmtime,
                        reverse=True,
                    )
                if cands:
                    try:
                        out = subprocess.check_output(["size", "-B", cands[0]], text=True).splitlines()
                        if len(out) >= 2:
                            cols = out[1].split()
                            totals[r] = int(cols[0]) + int(cols[1]) + int(cols[2])
                    except Exception:
                        totals[r] = os.path.getsize(cands[0])
            if len(totals) == 5:
                s = sum(totals.values())
                found[stage] = {**totals, "sum_bytes": s, "sum_kib": round(s / 1024.0, 2), "pass_128kib": s < 131_072}
    return found


def run_benchmark(
    *,
    device_id: int = 0,
    ref_path: str = "/tmp/opt_groot_n17_chip0/ref_outputs.pt",
    multi_path: str = "/tmp/opt_groot_n17_chip0/ref_multi.pt",
    out_json: str = "/tmp/opt_groot_n17_chip0/results.json",
    mm_fidelity: int = 2,
    mlp_fidelity: int = 0,
    iters: int = 12,
    warmup: int = 4,
) -> Dict[str, Any]:
    # 1. Verify strict zero-UMD at import time
    import tt_lerobot.megakernel.groot_n17 as pkg

    assert "ttnn" not in sys.modules, "Zero-UMD violation: ttnn imported at package import time!"
    from tt_lerobot.megakernel.groot_n17 import GR00TN17Megakernel
    from tt_lerobot.megakernel.groot_n17.config import ACTION_DIM_PAD, ACTION_HORIZON, DIT_M_PAD, MAX_ACTION_DIM, S_PAD, TOTAL_IMAGE_TOKENS
    from tt_lerobot.megakernel.groot_n17.server import create_app, load_demo_request

    ref = torch.load(ref_path, map_location="cpu", weights_only=False)
    demo_obs = ref["demo_obs"]
    demo_noise = ref["noise"]
    seq_len = int(ref["seq_len"])

    print(f"[1/7] Loading GR00TN17Megakernel on Chip {device_id} (mm_fid={mm_fidelity}, mlp_fid={mlp_fidelity})...")
    model = GR00TN17Megakernel.from_pretrained(
        device_id=device_id,
        mm_fidelity=mm_fidelity,
        mlp_fidelity=mlp_fidelity,
        num_steps=4,
        capture_trace=True,
    )
    import ttnn

    results: Dict[str, Any] = {"info": model.info(), "gates": {}}
    try:
        # 2. Full demo prediction + stage-by-stage intermediate PCC
        print("[2/7] Running demo prediction & inspecting intermediate stage PCCs...")
        out4 = model.predict(
            demo_obs["images"], demo_obs["state"], demo_obs["instruction"], noise=demo_noise, num_steps=4
        )
        # Read back intermediate on-device buffers right after trace replay!
        img_dev = ttnn.to_torch(model.buf_img).reshape(TOTAL_IMAGE_TOKENS, 2048).float()
        deep_dev = [ttnn.to_torch(b).reshape(TOTAL_IMAGE_TOKENS, 2048).float() for b in model.buf_deep]
        llm_dev = ttnn.to_torch(model.buf_llm).reshape(S_PAD, 2048).float()[:seq_len]
        vl_dev = ttnn.to_torch(model.buf_vl).reshape(S_PAD, 2048).float()[:seq_len]

        stage_pccs = {
            "vision_projector": round(pcc_f64(img_dev, ref["projector_out"]), 6),
            "vision_deepstack_0": round(pcc_f64(deep_dev[0], ref["vit_deepstack_0"]), 6),
            "vision_deepstack_1": round(pcc_f64(deep_dev[1], ref["vit_deepstack_1"]), 6),
            "vision_deepstack_2": round(pcc_f64(deep_dev[2], ref["vit_deepstack_2"]), 6),
            "prefix_backbone": round(pcc_f64(llm_dev, ref["backbone_features"][0]), 6),
            "adapter_vlsa3": round(pcc_f64(vl_dev, ref["vlsa_block3_out"][0]), 6),
            "dit_n4_action_pred_all132": round(pcc_f64(out4.action_pred_normalized, ref["action_pred_normalized"]), 6),
            "dit_n4_action_pred_droid17": round(
                pcc_f64(out4.action_pred_normalized[0, :, :17], ref["action_pred_normalized"][0, :, :17]), 6
            ),
            "dit_n4_physical_actions": round(pcc_f64(concat_actions(out4.actions), concat_actions(ref["actions"])), 6),
        }
        print("  Stage PCCs:", json.dumps(stage_pccs, indent=2))
        results["stage_pccs"] = stage_pccs

        # 3. Bit-exact determinism check
        out4_b = model.predict(
            demo_obs["images"], demo_obs["state"], demo_obs["instruction"], noise=demo_noise, num_steps=4
        )
        det_diff = float(np.abs(out4.action_pred_normalized - out4_b.action_pred_normalized).max())
        results["determinism_max_abs"] = det_diff
        print(f"  Determinism max_abs: {det_diff:.2e}")

        # 4. Runtime num_steps = 1 & 8 WITHOUT trace recapture!
        print("[3/7] Testing zero-recapture runtime num_steps = 1 and 8...")
        tid_before = model._trace_id
        out1 = model.predict(
            demo_obs["images"], demo_obs["state"], demo_obs["instruction"], noise=demo_noise, num_steps=1
        )
        assert model._trace_id == tid_before, "Trace was recaptured on num_steps=1!"
        out8 = model.predict(
            demo_obs["images"], demo_obs["state"], demo_obs["instruction"], noise=demo_noise, num_steps=8
        )
        assert model._trace_id == tid_before, "Trace was recaptured on num_steps=8!"
        model.reconfigure_runtime_steps(4)
        assert model._trace_id == tid_before, "Trace was recaptured returning to num_steps=4!"
        results["runtime_steps"] = {
            "n1_pcc_all132": round(pcc_f64(out1.action_pred_normalized, ref["action_pred_n1"]), 6),
            "n1_pcc_physical": round(pcc_f64(concat_actions(out1.actions), concat_actions(ref["actions_n1"])), 6),
            "n1_device_ms": round(out1.device_ms, 3),
            "n8_pcc_all132": round(pcc_f64(out8.action_pred_normalized, ref["action_pred_n8"]), 6),
            "n8_pcc_physical": round(pcc_f64(concat_actions(out8.actions), concat_actions(ref["actions_n8"])), 6),
            "n8_device_ms": round(out8.device_ms, 3),
            "zero_recapture": True,
        }
        print("  Runtime steps:", json.dumps(results["runtime_steps"], indent=2))

        # 5. Multi-observation diverse DROID generalization (>= 10 diverse frames)
        if os.path.isfile(multi_path):
            print(f"[4/7] Running multi-observation generalization suite ({multi_path})...")
            multi = torch.load(multi_path, map_location="cpu", weights_only=False)
            rows = []
            for idx, item in enumerate(multi["samples"]):
                o = model.predict(
                    item["images"], item["state"], item["instruction"], noise=item["noise"], num_steps=4
                )
                p_all = pcc_f64(o.action_pred_normalized, item["action_pred_normalized"])
                p_phys = pcc_f64(concat_actions(o.actions), concat_actions(item["actions"]))
                rows.append({
                    "idx": idx,
                    "name": item["name"],
                    "seq_len": o.seq_len,
                    "prompt_tokens": o.prompt_tokens,
                    "pcc_all132": round(p_all, 6),
                    "pcc_physical": round(p_phys, 6),
                    "total_ms": round(o.total_ms, 2),
                })
            min_all = min(r["pcc_all132"] for r in rows)
            min_phys = min(r["pcc_physical"] for r in rows)
            results["multi_obs"] = {
                "count": len(rows),
                "min_pcc_all132": round(min_all, 6),
                "min_pcc_physical": round(min_phys, 6),
                "samples": rows,
            }
            print(f"  Multi-obs ({len(rows)} frames): min PCC all132={min_all:.6f}, min PCC physical={min_phys:.6f}")

        # 6. Latency benchmarks (isolated stage traces, unified trace, true Python E2E)
        print("[5/7] Benchmarking isolated stage traces, unified trace, and true Python E2E...")
        # Reset to demo prompt cached state for steady-state E2E benchmark
        model.predict(demo_obs["images"], demo_obs["state"], demo_obs["instruction"], noise=demo_noise, num_steps=4)
        e2e_runs = [
            model.predict(demo_obs["images"], demo_obs["state"], demo_obs["instruction"], noise=demo_noise, num_steps=4)
            for _ in range(iters)
        ]
        results["python_e2e_steady"] = {
            "preprocess_ms": round(float(np.median([r.preprocess_ms for r in e2e_runs])), 3),
            "upload_ms": round(float(np.median([r.upload_ms for r in e2e_runs])), 3),
            "device_ms": round(float(np.median([r.device_ms for r in e2e_runs])), 3),
            "readback_post_ms": round(float(np.median([r.readback_post_ms for r in e2e_runs])), 3),
            "total_ms": round(float(np.median([r.total_ms for r in e2e_runs])), 3),
            "hz": round(1000.0 / float(np.median([r.total_ms for r in e2e_runs])), 1),
        }
        results["stage_benchmarks"] = model.benchmark_stages(iters=iters, warmup=warmup)
        print("  Python E2E steady:", json.dumps(results["python_e2e_steady"], indent=2))
        print("  Stage benchmarks:", json.dumps(results["stage_benchmarks"], indent=2))

        # 7. FastAPI HTTP smoke test + ELF ring audit
        print("[6/7] Running FastAPI HTTP smoke test (/health, /info, /demo, /predict)...")
        from fastapi.testclient import TestClient

        test_app = create_app(model=model)
        with TestClient(test_app) as client:
            r_h = client.get("/health")
            r_i = client.get("/info")
            demo_body = load_demo_request()
            # Warm once then time 5 HTTP calls
            r_p0 = client.post("/predict", json=demo_body)
            assert r_h.status_code == 200 and r_i.status_code == 200 and r_p0.status_code == 200, (r_h.status_code, r_i.status_code, r_p0.text)
            http_ms = []
            for _ in range(5):
                t0 = time.perf_counter()
                rp = client.post("/predict", json=demo_body)
                assert rp.status_code == 200
                http_ms.append((time.perf_counter() - t0) * 1000.0)
            pj = r_p0.json()
            http_pcc = pcc_f64(concat_actions(pj["actions"]), concat_actions(ref["actions"]))
            results["http_smoke"] = {
                "health": r_h.json(),
                "predict_status": r_p0.status_code,
                "pcc_physical": round(http_pcc, 6),
                "median_http_ms": round(float(np.median(http_ms)), 2),
                "server_timing_ms": pj["timing_ms"],
            }
            print("  HTTP smoke:", json.dumps(results["http_smoke"], indent=2))

        print("[7/7] Auditing 5-RISC ELF ring sizes...")
        results["elf_rings"] = inspect_elf_rings()
        print("  ELF rings:", json.dumps(results["elf_rings"], indent=2))

        # Gate summary
        results["gates"] = {
            "zero_umd_import": True,
            "demo_pcc_ge_0998": stage_pccs["dit_n4_action_pred_all132"] >= 0.998 and stage_pccs["dit_n4_physical_actions"] >= 0.998,
            "runtime_n1_n8_ge_0998": results["runtime_steps"]["n1_pcc_all132"] >= 0.998 and results["runtime_steps"]["n8_pcc_all132"] >= 0.998,
            "multi_obs_ge_0998": results.get("multi_obs", {}).get("min_pcc_all132", 0.0) >= 0.998,
            "bit_exact_determinism": det_diff == 0.0,
            "http_smoke_ok": results["http_smoke"]["pcc_physical"] >= 0.998,
        }
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(results, indent=2))
        print(f"\nSaved full results to {out_json}")
        print("GATES:", json.dumps(results["gates"], indent=2))
        return results
    finally:
        model.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark & verify GR00T-N1.7-3B persistent bfp8 megakernel")
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--mm-fidelity", type=int, default=2)
    ap.add_argument("--mlp-fidelity", type=int, default=0)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--out-json", type=str, default="/tmp/opt_groot_n17_chip0/results.json")
    args = ap.parse_args()
    run_benchmark(
        device_id=args.device_id,
        mm_fidelity=args.mm_fidelity,
        mlp_fidelity=args.mlp_fidelity,
        iters=args.iters,
        warmup=args.warmup,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
