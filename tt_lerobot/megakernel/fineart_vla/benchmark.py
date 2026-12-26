# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Silicon verification, PyTorch golden parity, ELF ring footprint, and FastAPI smoke suite for FineART-VLA."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    d = float((a.norm() * b.norm()).item())
    return float((a @ b).item() / d) if d > 0 else float("nan")


def measure_elf_ring_footprints(cache_dir: Path) -> Dict[str, Any]:
    """Measure exact 5-RISC ELF LOAD segment ring footprints in ``TT_METAL_CACHE`` (gate < 128 KiB)."""
    if not cache_dir.exists():
        return {"gate_bytes": 131_072, "programs": {}, "all_pass": False}

    by_fam: Dict[str, Dict[str, int]] = {}
    for kdir in sorted(cache_dir.rglob("*.elf")):
        if kdir.name.endswith(".xip.elf") or "firmware" in str(kdir):
            continue
        kname = kdir.parent.parent.parent.name
        if kname.startswith("pe_"):
            fam = "VISION_PREFIX"
        elif kname.startswith("mk_"):
            fam = "FINEART_EXPERT"
        elif kname.startswith("dec_"):
            fam = "SUBTASK_DECODE"
        else:
            continue
        size_bytes = 0
        try:
            out = subprocess.check_output(["readelf", "-lW", str(kdir)], text=True, stderr=subprocess.DEVNULL)
            for line in out.splitlines():
                parts = line.split()
                if parts and parts[0] == "LOAD":
                    memsz = int(parts[5], 16)
                    size_bytes += (memsz + 63) & ~63
        except Exception:
            size_bytes = kdir.stat().st_size
        by_fam.setdefault(fam, {})[kdir.name] = max(by_fam.get(fam, {}).get(kdir.name, 0), size_bytes)

    summary: Dict[str, Any] = {}
    for fam, max_by_risc in sorted(by_fam.items()):
        total_5risc = sum(max_by_risc.values())
        ring_est = total_5risc + 2048  # +2 KiB conservative RT/CB/sem config overhead
        summary[fam] = {
            "per_risc_bytes": max_by_risc,
            "elf_sum_bytes": total_5risc,
            "ring_est_bytes": ring_est,
            "under_128kib": ring_est < 131_072,
        }
    all_pass = len(summary) == 3 and all(v["under_128kib"] for v in summary.values())
    return {"gate_bytes": 131_072, "programs": summary, "all_pass": all_pass}


def run_verification(
    golden_path: str = "/tmp/track5a_fineart_chip2/ref_golden.pt",
    out_json: str = "/tmp/track5a_fineart_chip2/results.json",
    weights: str = "lerobot/FineART-VLA-subtask-midtrained",
    lm_head_dtype: str = "bfp8",
    device_id: int = 0,
) -> Dict[str, Any]:
    from PIL import Image

    from .model import FineARTVLAMegakernel
    from .server import create_app

    golden = torch.load(golden_path, map_location="cpu", weights_only=False)
    samples = golden["samples"]
    print(f"Loaded {len(samples)} golden samples from {golden_path}", flush=True)

    model = FineARTVLAMegakernel.from_pretrained(
        weights,
        device_id=device_id,
        lm_head_dtype=lm_head_dtype,
    )
    try:
        model.warmup()
        info = model.info()
        print("Model info:", json.dumps(info, indent=2), flush=True)

        # 0. Verify standalone FineARTVLAPreprocessor matches saved LeRobot PolicyProcessorPipeline bit-for-bit!
        pre_checks = []
        for s in samples:
            cam_list = [s["cams"][k] for k in model.camera_keys]
            imgs_our = model.preprocessor.preprocess_images_batch(cam_list)
            imgs_ref = torch.cat(s["images_pre"], dim=0)
            img_diff = float((imgs_our - imgs_ref).abs().max().item())

            hl_t, hl_m = model.preprocessor.tokenize_high_level(s["task"])
            hl_exact = bool(torch.equal(hl_t, s["hl_tokens"]) and torch.equal(hl_m, s["hl_mask"]))

            sub_for_act = s["subtask_text"] if s["subtask_text"] else s["task"]
            ll_t, ll_m = model.preprocessor.tokenize_low_level(sub_for_act, s["state"])
            ll_exact = bool(torch.equal(ll_t, s["ll_tokens"]) and torch.equal(ll_m, s["ll_mask"]))

            post_our = model.preprocessor.postprocess_actions(s["actions_norm"][10])
            post_diff = float((torch.from_numpy(post_our) - s["actions_post"][10][0]).abs().max().item())
            pre_checks.append(
                {
                    "idx": s["idx"],
                    "img_max_diff": img_diff,
                    "hl_tok_exact": hl_exact,
                    "ll_tok_exact": ll_exact,
                    "post_max_diff": post_diff,
                }
            )
        print("Preprocessor parity:", pre_checks, flush=True)

        # 1. System 1 Continuous Action Parity (N = 1, 5, 10 across all 5 observations!) + Determinism
        sys1_parity: Dict[str, List[Dict[str, Any]]] = {"1": [], "5": [], "10": []}
        determinism_max_diff = 0.0
        for n_steps in (1, 5, 10):
            for s in samples:
                imgs = torch.cat(s["images_pre"], dim=0)
                act_tt, s1_info = model.sample_actions(
                    imgs,
                    s["ll_tokens"],
                    s["ll_mask"],
                    noise=s["noise"],
                    num_steps=n_steps,
                    return_info=True,
                )
                ref_norm = s["actions_norm"][n_steps]
                pcc_32 = _pcc(act_tt, ref_norm)
                pcc_14 = _pcc(act_tt[:, :, :14], ref_norm[:, :, :14])
                mae_14 = float((act_tt[:, :, :14] - ref_norm[:, :, :14]).abs().mean().item())
                post_tt = torch.from_numpy(model.preprocessor.postprocess_actions(act_tt))
                pcc_post = _pcc(post_tt, s["actions_post"][n_steps][0])

                if n_steps == 10 and s["idx"] == 0:
                    act_tt2 = model.sample_actions(
                        imgs, s["ll_tokens"], s["ll_mask"], noise=s["noise"], num_steps=10
                    )
                    determinism_max_diff = float((act_tt - act_tt2).abs().max().item())

                rec = {
                    "idx": s["idx"],
                    "pcc_14": round(pcc_14, 6),
                    "pcc_32": round(pcc_32, 6),
                    "pcc_post": round(pcc_post, 6),
                    "mae_14": round(mae_14, 6),
                    "device_ms": s1_info["device_ms"],
                }
                sys1_parity[str(n_steps)].append(rec)
                print(
                    f"[Sys1 N={n_steps:2d} Obs {s['idx']}] pcc_14={pcc_14:.6f} pcc_32={pcc_32:.6f} pcc_post={pcc_post:.6f} mae_14={mae_14:.5f} dev={s1_info['device_ms']:.2f}ms",
                    flush=True,
                )

        # Restore default 10-step arenas for benchmarking
        model._update_expert_steps_if_needed(model.default_num_steps)

        # 2. System 2 Subtask Generation Parity (on-device 257k greedy + hidden state PCC!)
        sys2_parity: List[Dict[str, Any]] = []
        tot_toks = 0
        tot_match = 0
        exact_text_matches = 0
        for s in samples:
            imgs = torch.cat(s["images_pre"], dim=0)
            gen_ids, s2_info = model.generate_subtask_tokens(
                imgs,
                s["hl_tokens"],
                s["hl_mask"],
                max_new_tokens=32,
                suppress_loc_tokens=True,
            )
            gen_text = model.preprocessor.decode_subtask(gen_ids)

            # Also capture teacher-forced / greedy hidden state PCC at step 0 (prefill) and across sequence
            gen_ids_h, s2_h_info = model.generate_subtask_tokens(
                imgs,
                s["hl_tokens"],
                s["hl_mask"],
                max_new_tokens=32,
                suppress_loc_tokens=True,
                return_hiddens=True,
            )
            h_tt = s2_h_info["hiddens"]
            h_ref = s["subtask_hiddens"]
            h0_pcc = _pcc(h_tt[0], h_ref[0])
            n_cmp = min(len(gen_ids), len(s["subtask_ids"]))
            matched = sum(int(gen_ids[i] == s["subtask_ids"][i]) for i in range(n_cmp))
            n_max = max(len(gen_ids), len(s["subtask_ids"]))
            tot_toks += n_max
            tot_match += matched
            exact_str = gen_text == s["subtask_text"]
            if exact_str:
                exact_text_matches += 1
            h_seq_pccs = [
                _pcc(h_tt[i], h_ref[i])
                for i in range(min(h_tt.shape[0], h_ref.shape[0]))
                if i == 0 or (i <= matched and all(gen_ids_h[j] == s["subtask_ids"][j] for j in range(i)))
            ]
            rec = {
                "idx": s["idx"],
                "task": s["task"],
                "ref_text": s["subtask_text"],
                "tt_text": gen_text,
                "exact_text_match": exact_str,
                "ref_ids": s["subtask_ids"],
                "tt_ids": gen_ids,
                "token_match": f"{matched}/{n_max}",
                "prefill_hidden_pcc": round(h0_pcc, 6),
                "min_matched_hidden_pcc": round(min(h_seq_pccs), 6) if h_seq_pccs else round(h0_pcc, 6),
                "prefill_ms": s2_info["prefill_ms"],
                "per_token_ms": s2_info["per_token_ms"],
                "decode_gbps": s2_info["decode_gbps"],
                "device_ms": s2_info["device_ms"],
            }
            sys2_parity.append(rec)
            print(
                f"[Sys2 Obs {s['idx']}] exact={exact_str} tok={matched}/{n_max} h0_pcc={h0_pcc:.6f} "
                f"per_tok={s2_info['per_token_ms']:.2f}ms ({s2_info['decode_gbps']:.1f} GB/s) "
                f"tt={gen_text!r} | ref={s['subtask_text']!r}",
                flush=True,
            )

        # 3. Pure Metal Trace Replay Benchmarks (System 1 + System 2 + Isolated Stages)
        bench = model.benchmark_replay(n_warmup=3, n_iters=20, sys2_decode_tokens=16)
        print("Benchmarks:", json.dumps(bench, indent=2), flush=True)

        # 4. FastAPI Server Smoke Test (/health, /info, /predict, /subtask, /hierarchical)
        from fastapi.testclient import TestClient

        app = create_app(model)
        client = TestClient(app)
        s0 = samples[0]
        imgs_b64 = []
        for k in model.camera_keys:
            arr = (s0["cams"][k].permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG")
            imgs_b64.append(base64.b64encode(buf.getvalue()).decode("ascii"))

        r_health = client.get("/health")
        r_info = client.get("/info")
        r_sub = client.post("/subtask", json={"images_b64": imgs_b64, "task": s0["task"], "max_new_tokens": 32})
        r_pred = client.post(
            "/predict",
            json={"images_b64": imgs_b64, "subtask": r_sub.json()["subtask"], "state": s0["state"].tolist(), "seed": 42},
        )
        r_hier = client.post(
            "/hierarchical",
            json={"images_b64": imgs_b64, "task": s0["task"], "state": s0["state"].tolist(), "seed": 42},
        )
        api_smoke = {
            "health_status": r_health.status_code,
            "info_status": r_info.status_code,
            "subtask_status": r_sub.status_code,
            "subtask_text": r_sub.json().get("subtask"),
            "predict_status": r_pred.status_code,
            "predict_shape": r_pred.json().get("shape"),
            "hierarchical_status": r_hier.status_code,
            "hierarchical_subtask": r_hier.json().get("subtask"),
            "hierarchical_shape": r_hier.json().get("shape"),
            "all_200": all(r.status_code == 200 for r in (r_health, r_info, r_sub, r_pred, r_hier)),
        }
        print("FastAPI smoke:", json.dumps(api_smoke, indent=2), flush=True)

        # 5. 5-RISC ELF Ring Footprints (< 128 KiB Gate)
        cache_dir = Path(os.environ.get("TT_METAL_CACHE", "/tmp/tt_metal_cache"))
        elf_footprints = measure_elf_ring_footprints(cache_dir)
        print("ELF footprints:", json.dumps(elf_footprints, indent=2), flush=True)

        min_s1_pcc = {
            k: min(r["pcc_14"] for r in recs) for k, recs in sys1_parity.items()
        }
        results = {
            "model_info": info,
            "preprocessor_parity": pre_checks,
            "system1_parity": sys1_parity,
            "system1_min_pcc_14": min_s1_pcc,
            "system1_determinism_max_diff": determinism_max_diff,
            "system2_parity": sys2_parity,
            "system2_summary": {
                "exact_text_matches": f"{exact_text_matches}/{len(samples)}",
                "token_agreement": f"{tot_match}/{tot_toks}",
                "token_agreement_pct": round(100.0 * tot_match / max(1, tot_toks), 2),
                "min_prefill_hidden_pcc": min(r["prefill_hidden_pcc"] for r in sys2_parity),
                "min_matched_hidden_pcc": min(r["min_matched_hidden_pcc"] for r in sys2_parity),
            },
            "benchmarks": bench,
            "fastapi_smoke": api_smoke,
            "elf_ring_footprints": elf_footprints,
        }
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(results, indent=2))
        print(f"Saved complete verification results -> {out_json}", flush=True)
        return results
    finally:
        model.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="FineART-VLA Blackhole Persistent Megakernel Verification & Benchmark")
    ap.add_argument("--golden", default="/tmp/track5a_fineart_chip2/ref_golden.pt")
    ap.add_argument("--out", default="/tmp/track5a_fineart_chip2/results.json")
    ap.add_argument("--weights", default="lerobot/FineART-VLA-subtask-midtrained")
    ap.add_argument("--lm-head-dtype", default="bfp8", choices=["bf16", "bfp8"])
    ap.add_argument("--device-id", type=int, default=0)
    args = ap.parse_args()
    run_verification(
        golden_path=args.golden,
        out_json=args.out,
        weights=args.weights,
        lm_head_dtype=args.lm_head_dtype,
        device_id=args.device_id,
    )


if __name__ == "__main__":
    main()
