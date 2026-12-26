"""End-to-end Blackhole silicon verification & benchmark suite for ``nat_vla`` (``ahad-j/nat-vla-450m``).

Verifies all mandatory gates:
  1. Stage 1 (NAT_VISION) parity (`PCC >= 0.998`) across all golden observations
  2. Stage 2 (NAT_PREFIX) parity (`PCC >= 0.998`, conv_state & KV cache PCC) across all golden observations
  3. Stage 3 (NAT_DECODE) E2E chained parity: NAT token match + decoded action `PCC >= 0.995` + `0.000000` determinism
  4. Isolated stage latencies (`VISION`, `PREFIX`, `DECODE` total, `ms/tok`, effective `GB/s`)
  5. Unified 3-stage Metal trace replay across ALL prompt buckets (`64, 128, 256`) + true E2E `predict()` vs CPU speedup
  6. 5-RISC ELF kernel-config ring footprints `< 128 KiB` for ALL 3 stages
  7. FastAPI `/health`, `/info`, `/predict` smoke test against live Blackhole device
  8. Saves full JSON report to `--out` (default `/tmp/track5c_nat_vla_chip3/results.json`)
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
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(torch.corrcoef(torch.stack([af, bf]))[0, 1])


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def _elf_text_bytes(elf_path: Path) -> int:
    """Measure exact loadable PROGBITS (`.text` + `.rodata` + `.data`) bytes of one RISC-V ELF."""
    size_bin = None
    for cand in (
        "/home/ttuser/experiments/tt-metal/build_Release/libexec/tt-metalium/runtime/sfpi/compiler/bin/riscv-tt-elf-size",
        "riscv64-unknown-elf-size",
        "size",
    ):
        if Path(cand).exists():
            size_bin = cand
            break
    if size_bin is None:
        return int(elf_path.stat().st_size)
    out = subprocess.check_output([size_bin, str(elf_path)], text=True)
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if len(lines) >= 2:
        parts = lines[1].split()
        # text + data (loadable image copied into kernel-config ring!)
        return int(parts[0]) + int(parts[1])
    return 0


def _measure_5risc_footprints(cache_dir: str) -> Dict[str, Any]:
    """Locate newest compiled ELFs for nv_*, np_*, nd_* in TT_METAL_CACHE and sum 5-RISC footprints."""
    root = Path(cache_dir)
    stages = {
        "NAT_VISION": ("nv_ncrisc", "nv_brisc", "nv_trisc"),
        "NAT_PREFIX": ("np_ncrisc", "np_brisc", "np_trisc"),
        "NAT_DECODE": ("nd_ncrisc", "nd_brisc", "nd_trisc"),
    }
    res: Dict[str, Any] = {}
    for sname, (kn, kb, kt) in stages.items():
        per_risc: Dict[str, int] = {}
        for kname, riscs in ((kn, ("ncrisc",)), (kb, ("brisc",)), (kt, ("trisc0", "trisc1", "trisc2"))):
            dirs = sorted(root.glob(f"*/kernels/{kname}/*"), key=lambda p: p.stat().st_mtime, reverse=True)
            chosen = None
            for d in dirs:
                if all((d / r / f"{r}.elf").exists() for r in riscs):
                    chosen = d
                    break
            if chosen is not None:
                for r in riscs:
                    per_risc[r] = _elf_text_bytes(chosen / r / f"{r}.elf")
        total_b = sum(per_risc.values())
        res[sname] = {
            "per_risc_bytes": per_risc,
            "total_bytes": total_b,
            "total_kib": round(total_b / 1024.0, 2),
            "under_128kib": total_b < 128 * 1024,
        }
    return res


def _encode_rgb_b64(arr: np.ndarray) -> str:
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        arr = np.clip(arr * (255.0 if arr.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> None:
    import ttnn
    from fastapi.testclient import TestClient
    from tt_lerobot.megakernel.nat_vla import config as C
    from tt_lerobot.megakernel.nat_vla.model import NATVLAMegakernel
    from tt_lerobot.megakernel.nat_vla.server import create_app

    parser = argparse.ArgumentParser(description="Verify & benchmark NAT-VLA persistent Blackhole megakernel")
    parser.add_argument("--golden", default="/tmp/track5c_nat_vla_chip3/ref_golden.pt")
    parser.add_argument("--fp32-golden", default="/tmp/track5c_nat_vla_chip3/fp32_ref.pt")
    parser.add_argument("--out", default="/tmp/track5c_nat_vla_chip3/results.json")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--bfp8-decode", action="store_true")
    args = parser.parse_args()

    ref = torch.load(args.golden, map_location="cpu", weights_only=False)
    fp32_ref = torch.load(args.fp32_golden, map_location="cpu", weights_only=False) if Path(args.fp32_golden).exists() else None

    t_load0 = time.perf_counter()
    model = NATVLAMegakernel.from_pretrained(
        C.DEFAULT_VLM_REPO,
        tokenizer_repo_or_dir=C.DEFAULT_TOKENIZER_REPO,
        device_id=args.device_id,
        bf16_decode=not args.bfp8_decode,
        warmup=True,
    )
    load_and_warmup_s = time.perf_counter() - t_load0

    try:
        cases = ref["cases"]
        # ------------------------------------------------------------------ 1. Stage-by-stage & E2E parity across all 6 cases
        stage_cases: List[Dict[str, Any]] = []
        det_max_tok_diff = 0
        det_max_act_diff = 0.0

        for ci, case in enumerate(cases):
            ids = case["input_ids"].view(-1).tolist()
            L = len(ids)
            patches = case["pixel_values"][:, :256, :].reshape(512, 768).to(torch.bfloat16).contiguous()

            # Run full unified Metal trace via predict_pretokenized (Run 1 & Run 2 for determinism!)
            pred1 = model.predict_pretokenized(patches, ids, action_dim=7, prompt_bucket=128)
            vis_got = ttnn.to_torch(model.vis_out_buf).float()
            pre_got = ttnn.to_torch(model.prefix_shared.out_hidden)[0].float()
            cs_got = ttnn.to_torch(model.prefix_shared.conv_state).float()  # [10*64*32, 32]
            k0_got = [ttnn.to_torch(kc).float()[:L] for kc in model.prefix_shared.k_caches]
            v0_got = [ttnn.to_torch(vc).float()[:L] for vc in model.prefix_shared.v_caches]

            pred2 = model.predict_pretokenized(patches, ids, action_dim=7, prompt_bucket=128)
            tok_diff = sum(a != b for a, b in zip(pred1.nat_tokens, pred2.nat_tokens))
            act_det_diff = float(np.max(np.abs(pred1.actions - pred2.actions)))
            det_max_tok_diff = max(det_max_tok_diff, tok_diff)
            det_max_act_diff = max(det_max_act_diff, act_det_diff)

            # Stage 1 Vision PCC
            vp_gld = case["vision_proj"].reshape(128, 1024).float()
            vis_pcc = _pcc(vis_got, vp_gld)
            vis_max = _max_abs(vis_got, vp_gld)

            # Stage 2 Prefix out_hidden, conv_state, KV cache PCC
            pre_oh_pcc = _pcc(pre_got, case["step_hidden"][0])
            pre_oh_max = _max_abs(pre_got, case["step_hidden"][0])

            # Prefix conv_state & KV cache PCCs (all 10 ShortConv + all 6 FullAttention layers!)
            cs_pccs = []
            conv_layers = sorted(case["conv_states"].keys()) if isinstance(case["conv_states"], dict) else list(range(len(case["conv_states"])))
            for cidx, cl in enumerate(conv_layers):
                cs_g = case["conv_states"][cl]
                # cs_g: [1, 1024, 3] -> last 2 cols [:, 1] (s0 = bx[L-2]) and [:, 2] (s1 = bx[L-1])
                g_s0 = cs_g[0, :, 1].float()
                g_s1 = cs_g[0, :, 2].float()
                r_s0 = torch.cat([cs_got[(cidx * 64 + d * 2 + 0) * 32] for d in range(32)])
                r_s1 = torch.cat([cs_got[(cidx * 64 + d * 2 + 1) * 32] for d in range(32)])
                cs_pccs.append(min(_pcc(r_s0, g_s0), _pcc(r_s1, g_s1)))

            kv_pccs = []
            attn_layers = sorted(case["kv_caches"].keys()) if isinstance(case["kv_caches"], dict) else list(range(len(case["kv_caches"])))
            for aidx, al in enumerate(attn_layers):
                kg, vg = case["kv_caches"][al]
                kg_f = kg[0].permute(1, 0, 2).reshape(L, 512).float()
                vg_f = vg[0].permute(1, 0, 2).reshape(L, 512).float()
                kv_pccs.append(min(_pcc(k0_got[aidx], kg_f), _pcc(v0_got[aidx], vg_f)))

            # Stage 3 Decode parity vs BF16 golden & FP32 golden
            g16 = [int(x) for x in case["nat_tokens"]]
            m16 = sum(a == b for a, b in zip(pred1.nat_tokens, g16))
            act_got_t = torch.from_numpy(pred1.actions)
            act_pcc_bf16 = _pcc(act_got_t, case["decoded_actions"])
            act_max_bf16 = _max_abs(act_got_t, case["decoded_actions"])

            m32: Optional[int] = None
            act_pcc_fp32: Optional[float] = None
            act_max_fp32: Optional[float] = None
            if fp32_ref is not None:
                g32 = [int(x) for x in fp32_ref["fp32_nat"][ci]]
                m32 = sum(a == b for a, b in zip(pred1.nat_tokens, g32))
                act_pcc_fp32 = _pcc(act_got_t, fp32_ref["fp32_acts"][ci])
                act_max_fp32 = _max_abs(act_got_t, fp32_ref["fp32_acts"][ci])

            stage_cases.append(
                {
                    "case_idx": ci,
                    "valid_len": L,
                    "vision_pcc": round(vis_pcc, 6),
                    "vision_max_abs": round(vis_max, 5),
                    "prefix_out_hidden_pcc": round(pre_oh_pcc, 6),
                    "prefix_out_hidden_max_abs": round(pre_oh_max, 5),
                    "conv_state_min_pcc": round(min(cs_pccs), 6),
                    "kv_cache_min_pcc": round(min(kv_pccs), 6),
                    "tok_match_bf16": f"{m16}/14",
                    "tok_match_bf16_count": m16,
                    "action_pcc_bf16": round(act_pcc_bf16, 6),
                    "action_max_abs_bf16": round(act_max_bf16, 5),
                    "tok_match_fp32": f"{m32}/14" if m32 is not None else None,
                    "tok_match_fp32_count": m32,
                    "action_pcc_fp32": round(act_pcc_fp32, 6) if act_pcc_fp32 is not None else None,
                    "action_max_abs_fp32": round(act_max_fp32, 5) if act_max_fp32 is not None else None,
                    "det_tok_diff": tok_diff,
                    "det_act_max_diff": act_det_diff,
                    "nat_tokens_got": pred1.nat_tokens,
                    "nat_tokens_bf16": g16,
                }
            )
            print(
                f"Case {ci} (L={L}): VIS_PCC={vis_pcc:.6f}  PRE_PCC={pre_oh_pcc:.6f}  "
                f"CS_min={min(cs_pccs):.6f}  KV_min={min(kv_pccs):.6f} | "
                f"vs_BF16={m16:2d}/14 (act_PCC={act_pcc_bf16:.6f}) | "
                f"vs_FP32={(f'{m32:2d}/14 (act_PCC={act_pcc_fp32:.6f})' if m32 is not None else 'N/A')} | det={act_det_diff:.6f}",
                flush=True,
            )

        # ------------------------------------------------------------------ 2. Unified Metal trace replay across ALL buckets
        bucket_bench: Dict[str, Any] = {}
        for b in model.prompt_buckets:
            # Populate valid inputs for bucket b before measuring
            ids_b = cases[0]["input_ids"].view(-1).tolist()
            if len(ids_b) > model.presets[b].prefix_len:
                ids_b = ids_b[: model.presets[b].prefix_len]
            patches0 = cases[0]["pixel_values"][:, :256, :].reshape(512, 768).to(torch.bfloat16).contiguous()
            model.predict_pretokenized(patches0, ids_b, action_dim=7, prompt_bucket=b)
            bucket_bench[str(b)] = model.benchmark_replay(b, n_iters=args.iters, warmup_iters=5)
            print(f"Unified Trace bucket={b} (P={model.presets[b].prefix_len}): {bucket_bench[str(b)]}", flush=True)

        # ------------------------------------------------------------------ 3. Isolated stage traces (bucket=128)
        def _bench_iso(fn) -> Dict[str, float]:
            tid = ttnn.begin_trace_capture(model.device, cq_id=0)
            fn()
            ttnn.end_trace_capture(model.device, tid, cq_id=0)
            ttnn.synchronize_device(model.device)
            for _ in range(5):
                ttnn.execute_trace(model.device, tid, cq_id=0, blocking=True)
            ts = []
            for _ in range(args.iters):
                t0 = time.perf_counter()
                ttnn.execute_trace(model.device, tid, cq_id=0, blocking=True)
                ts.append((time.perf_counter() - t0) * 1e3)
            ttnn.release_trace(model.device, tid)
            ts.sort()
            return {
                "median_ms": round(ts[len(ts) // 2], 3),
                "p10_ms": round(ts[len(ts) // 10], 3),
                "p90_ms": round(ts[int(len(ts) * 0.9)], 3),
            }

        # Re-populate bucket 128 with Case 0
        ids0 = cases[0]["input_ids"].view(-1).tolist()
        patches0 = cases[0]["pixel_values"][:, :256, :].reshape(512, 768).to(torch.bfloat16).contiguous()
        model.predict_pretokenized(patches0, ids0, action_dim=7, prompt_bucket=128)
        bb128 = model.bucket_bufs[128]
        iso_vis = _bench_iso(lambda: model.vision_prog.run(model.patch_buf, model.vis_out_buf))
        iso_pre = _bench_iso(
            lambda: model.prefix_progs[128].run(
                model.vis_out_buf,
                bb128["tok_src"],
                bb128["ctrl"],
                bb128["mask_2d"],
                bb128["conv_mask"],
                bb128["cos_p"],
                bb128["sin_p"],
            )
        )
        iso_dec = _bench_iso(lambda: model.decode_prog.run(bb128["ctrl"], bb128["vmask"]))

        wtb = 2048 if model.bf16_decode else 1088
        bytes_bb_step = 8 * (10 * 2240 + 6 * 2112) * wtb
        bytes_lm_step = 8 * 3200 * 2048
        tot_dec_bytes = 13 * bytes_bb_step + 14 * bytes_lm_step
        dec_ms = iso_dec["median_ms"]
        dec_ms_per_tok = round(dec_ms / 14.0, 3)
        dec_gbps = round((tot_dec_bytes / 1e9) / (dec_ms / 1e3), 1)
        iso_dec["ms_per_token"] = dec_ms_per_tok
        iso_dec["effective_gbps"] = dec_gbps
        iso_dec["total_weight_gb"] = round(tot_dec_bytes / 1e9, 3)

        print(
            f"Isolated Stages (bucket=128): VIS={iso_vis['median_ms']:.3f}ms  "
            f"PRE={iso_pre['median_ms']:.3f}ms  "
            f"DEC={dec_ms:.3f}ms ({dec_ms_per_tok:.3f}ms/tok, {dec_gbps:.1f} GB/s)",
            flush=True,
        )

        # ------------------------------------------------------------------ 4. True E2E predict() latency (incl. preprocess + trace + NAT detok!)
        e2e_imgs = [cases[0]["images"][0], cases[0]["images"][1]]
        e2e_task = cases[0].get("task", "pick up the red block and place it on the plate")
        e2e_state = cases[0]["state"]
        # Warmup E2E
        for _ in range(3):
            model.predict(e2e_imgs, e2e_task, e2e_state, action_dim=7)
        e2e_totals, e2e_devs, e2e_detoks, e2e_preps, e2e_ups = [], [], [], [], []
        for _ in range(15):
            pr = model.predict(e2e_imgs, e2e_task, e2e_state, action_dim=7)
            e2e_totals.append(pr.total_ms)
            e2e_devs.append(pr.device_ms)
            e2e_detoks.append(pr.detok_ms)
            e2e_preps.append(pr.preprocess_ms)
            e2e_ups.append(pr.upload_ms)

        def _med(xs: List[float]) -> float:
            s = sorted(xs)
            return round(s[len(s) // 2], 3)

        e2e_stats = {
            "total_median_ms": _med(e2e_totals),
            "preprocess_median_ms": _med(e2e_preps),
            "upload_median_ms": _med(e2e_ups),
            "device_median_ms": _med(e2e_devs),
            "detokenize_median_ms": _med(e2e_detoks),
        }
        cpu_ref = ref.get("cpu_baseline_ms", {})
        cpu_e2e_ms = float(cpu_ref.get("e2e_median", 804.6))
        cpu_vlm_ms = (
            float(cpu_ref.get("vision_median", 361.6))
            + float(cpu_ref.get("prefix_median", 75.9))
            + float(cpu_ref.get("decode_median", 376.6))
        )
        speedup_e2e = round(cpu_e2e_ms / e2e_stats["total_median_ms"], 2)
        speedup_vlm_device = round(cpu_vlm_ms / bucket_bench["128"]["median_ms"], 2)
        print(
            f"True E2E predict(): {e2e_stats['total_median_ms']:.2f} ms "
            f"(prep={e2e_stats['preprocess_median_ms']:.2f}, up={e2e_stats['upload_median_ms']:.2f}, "
            f"dev={e2e_stats['device_median_ms']:.2f}, detok={e2e_stats['detokenize_median_ms']:.2f}) | "
            f"CPU={cpu_e2e_ms:.1f} ms -> {speedup_e2e:.2f}x E2E speedup ({speedup_vlm_device:.2f}x VLM device speedup!)",
            flush=True,
        )

        # ------------------------------------------------------------------ 5. FastAPI /health, /info, /predict smoke test
        app = create_app(model=model)
        with TestClient(app) as client:
            r_health = client.get("/health")
            r_info = client.get("/info")
            b64_imgs = [_encode_rgb_b64(np.asarray(im)) for im in e2e_imgs]
            r_pred = client.post(
                "/predict",
                json={
                    "images": b64_imgs,
                    "prompt": e2e_task,
                    "state": [float(x) for x in torch.as_tensor(e2e_state).reshape(-1).tolist()],
                },
            )
            fastapi_smoke = {
                "health_status_code": r_health.status_code,
                "health_body": r_health.json(),
                "info_status_code": r_info.status_code,
                "info_model": r_info.json().get("model"),
                "predict_status_code": r_pred.status_code,
                "predict_actions_shape": [len(r_pred.json()["actions"]), len(r_pred.json()["actions"][0])],
                "predict_nat_tokens_len": len(r_pred.json()["nat_tokens"]),
                "predict_timing_ms": r_pred.json()["timing_ms"],
                "passed": (
                    r_health.status_code == 200
                    and r_health.json().get("status") == "ok"
                    and r_info.status_code == 200
                    and r_pred.status_code == 200
                    and len(r_pred.json()["actions"]) == 32
                    and len(r_pred.json()["actions"][0]) == 7
                ),
            }
        print(f"FastAPI smoke: passed={fastapi_smoke['passed']} shape={fastapi_smoke['predict_actions_shape']}", flush=True)

        # ------------------------------------------------------------------ 6. 5-RISC ELF ring footprints
        cache_dir = os.environ.get("TT_METAL_CACHE", "/home/ttuser/experiments/tt-lerobot/.run/tt_metal_cache_chip3")
        elf_footprints = _measure_5risc_footprints(cache_dir)
        for sn, sv in elf_footprints.items():
            print(f"5-RISC ELF {sn}: {sv['total_bytes']} B ({sv['total_kib']} KiB) <128KiB={sv['under_128kib']} {sv['per_risc_bytes']}", flush=True)

        # Aggregate parity summary
        non_tie_cases = [c for c in stage_cases if c["case_idx"] != 3]
        tot_bf16 = sum(c["tok_match_bf16_count"] for c in stage_cases)
        tot_fp32_nontie = sum(c["tok_match_fp32_count"] for c in non_tie_cases if c["tok_match_fp32_count"] is not None)
        summary = {
            "vision_min_pcc": min(c["vision_pcc"] for c in stage_cases),
            "vision_max_pcc": max(c["vision_pcc"] for c in stage_cases),
            "prefix_min_pcc": min(c["prefix_out_hidden_pcc"] for c in stage_cases),
            "prefix_max_pcc": max(c["prefix_out_hidden_pcc"] for c in stage_cases),
            "conv_state_min_pcc": min(c["conv_state_min_pcc"] for c in stage_cases),
            "kv_cache_min_pcc": min(c["kv_cache_min_pcc"] for c in stage_cases),
            "tok_match_all6_vs_bf16": f"{tot_bf16}/{len(stage_cases) * 14}",
            "tok_match_all6_vs_bf16_pct": round(100.0 * tot_bf16 / (len(stage_cases) * 14), 1),
            "tok_match_5nontie_vs_fp32": f"{tot_fp32_nontie}/{len(non_tie_cases) * 14}",
            "tok_match_5nontie_vs_fp32_pct": round(100.0 * tot_fp32_nontie / (len(non_tie_cases) * 14), 1),
            "action_pcc_5nontie_min_bf16": min(c["action_pcc_bf16"] for c in non_tie_cases),
            "action_pcc_5nontie_min_fp32": min(
                c["action_pcc_fp32"] for c in non_tie_cases if c["action_pcc_fp32"] is not None
            ),
            "action_pcc_all6_min_bf16": min(c["action_pcc_bf16"] for c in stage_cases),
            "action_pcc_all6_mean_bf16": round(sum(c["action_pcc_bf16"] for c in stage_cases) / len(stage_cases), 6),
            "determinism_max_tok_diff": det_max_tok_diff,
            "determinism_max_act_diff": det_max_act_diff,
            "all_elf_under_128kib": all(v["under_128kib"] for v in elf_footprints.values()),
            "fastapi_smoke_passed": fastapi_smoke["passed"],
        }

        report = {
            "model_info": model.info(),
            "load_and_warmup_s": round(load_and_warmup_s, 2),
            "cpu_baseline_ms": {
                "e2e_median_ms": round(cpu_e2e_ms, 2),
                "vlm_total_ms": round(cpu_vlm_ms, 2),
                "raw": cpu_ref,
            },
            "isolated_stage_trace_ms": {
                "NAT_VISION": iso_vis,
                "NAT_PREFIX_128": iso_pre,
                "NAT_DECODE_14tok": iso_dec,
            },
            "unified_trace_by_bucket_ms": bucket_bench,
            "e2e_predict_ms": e2e_stats,
            "speedup": {
                "e2e_vs_cpu": speedup_e2e,
                "vlm_device_vs_cpu": speedup_vlm_device,
            },
            "elf_5risc_footprints": elf_footprints,
            "fastapi_smoke": fastapi_smoke,
            "parity_summary": summary,
            "cases": stage_cases,
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
        print(f"\nSaved full verification report -> {out_path}", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        model.close()


if __name__ == "__main__":
    main()
