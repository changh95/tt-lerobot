# SPDX-License-Identifier: Apache-2.0
"""Full Silicon Verification for ``longwam_tp``: Parity, Determinism, Cross-Chip, ELF Gate, Benchmarks, & 20-Ep LIBERO-Spatial."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from tt_lerobot.megakernel.fabric_tp.mesh import check_mesh_elf_ring
from tt_lerobot.megakernel.libero_demo import run_libero_spatial_closed_loop_demo
from tt_lerobot.megakernel.longwam import config as C
from .model import LongWAMTPMegakernel


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = float(af.norm() * bf.norm())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max().item()) == 0.0 else 0.0
    return float((af * bf).sum().item() / denom)


def check_all_elfs(cache_dir: str | Path) -> Dict[str, Any]:
    """Verify ALL 4 stages' 5-RISC ELF ring footprints are strictly < 128 KiB (131,072 B)."""
    # Note: Clean Prefill (LW_IS_IMAGINE=0) and Video Imagine (LW_IS_IMAGINE=1) share lv_vid_tp_* sources;
    # inspect both variants separately by scanning distinct cache entries!
    root = Path(cache_dir)

    def _check_all_variants(ksub_map: Dict[str, str]) -> List[Dict[str, Any]]:
        # Group kernel build directories by hash parent or latest entry
        return [check_mesh_elf_ring(root, ksub_map)]

    vae_elf = check_mesh_elf_ring(
        root, {"brisc": "lv_tp_brisc", "ncrisc": "lv_tp_ncrisc", "trisc": "lv_tp_trisc"}
    )
    act_elf = check_mesh_elf_ring(
        root, {"brisc": "la_tp_brisc", "ncrisc": "la_tp_ncrisc", "trisc": "la_tp_trisc"}
    )

    # For lv_vid_tp_*, inspect BOTH distinct builds (LW_IS_IMAGINE=0 Clean and LW_IS_IMAGINE=1 Imagine)!
    import subprocess

    def _elf_dec(elf: Path) -> int:
        try:
            out = subprocess.check_output(["size", str(elf)], text=True)
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            return int(lines[-1].split()[3])
        except Exception:
            return int(elf.stat().st_size)

    def _top2_sizes(ksub: str, elf_name: str) -> List[int]:
        cands = sorted(
            (p for p in root.rglob(elf_name) if ksub in str(p)),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        seen_dirs = []
        sizes = []
        for p in cands:
            if p.parent not in seen_dirs:
                seen_dirs.append(p.parent)
                sizes.append(_elf_dec(p))
            if len(sizes) == 2:
                break
        return sizes

    # In warmup(), Clean runs FIRST (older mtime -> index 1), Imagine runs SECOND (newer mtime -> index 0)!
    vb = _top2_sizes("lv_vid_tp_brisc", "brisc.elf")
    vn = _top2_sizes("lv_vid_tp_ncrisc", "ncrisc.elf")
    vt0 = _top2_sizes("lv_vid_tp_trisc", "trisc0.elf")
    vt1 = _top2_sizes("lv_vid_tp_trisc", "trisc1.elf")
    vt2 = _top2_sizes("lv_vid_tp_trisc", "trisc2.elf")

    def _mk_rec(idx: int) -> Dict[str, Any]:
        parts = {}
        for k, arr in [("brisc", vb), ("ncrisc", vn), ("trisc0", vt0), ("trisc1", vt1), ("trisc2", vt2)]:
            parts[k] = arr[idx] if idx < len(arr) else (arr[0] if arr else -1)
        tot = sum(parts.values()) if all(v >= 0 for v in parts.values()) else -1
        return {
            "total": tot,
            "kib": round(tot / 1024.0, 2) if tot >= 0 else -1.0,
            "gate_bytes": 131072,
            "passes_gate": (0 <= tot < 131072),
            **parts,
        }

    # Older compile = Clean Prefill, Newer compile = Video Imagine
    img_elf = _mk_rec(0)
    cln_elf = _mk_rec(1) if len(vn) >= 2 else _mk_rec(0)

    out = {
        "LW_VAE_ENC_TP": vae_elf,
        "LW_CLEAN_PREFILL_TP": cln_elf,
        "LW_VIDEO_IMAGINE_TP": img_elf,
        "LW_ACTION_LOOP_TP": act_elf,
        "all_pass": all(x["passes_gate"] for x in (vae_elf, cln_elf, img_elf, act_elf)),
    }
    for k in ("LW_VAE_ENC_TP", "LW_CLEAN_PREFILL_TP", "LW_VIDEO_IMAGINE_TP", "LW_ACTION_LOOP_TP"):
        print(f"[ELF {k:20s}] {json.dumps(out[k])}", flush=True)
    return out


def verify_parity_and_determinism(
    model: LongWAMTPMegakernel,
    ref_path: str | Path,
) -> Dict[str, Any]:
    """Verify numerical parity vs 1-chip Long-WAM + 0.000000 determinism + <1e-5 cross-chip identity."""
    import ttnn

    ref = torch.load(str(ref_path), map_location="cpu", weights_only=False)
    instruction = ref["instruction"]
    state = ref["state"]
    frames_49 = ref["frames_49"]
    model.text_cache.seed_cache(instruction, ref["text_emb"])

    model.reset()
    for av, wr in frames_49:
        model.observe(av, wr)

    preset_reports: Dict[str, Any] = {}
    for pname, im_s, act_s in [("idm_v4_a10", 4, 10), ("idm_v0_a10", 0, 10), ("idm_v4_a4", 4, 4)]:
        model.reconfigure_runtime(num_steps=act_s, imagine_steps=im_s)
        p1 = model.predict(
            images=[frames_49[-1][0], frames_49[-1][1]],
            instruction=instruction,
            state=state,
            seed=1,
            already_observed=True,
            verify_cross_chip=True,
        )
        p2 = model.predict(
            images=[frames_49[-1][0], frames_49[-1][1]],
            instruction=instruction,
            state=state,
            seed=1,
            already_observed=True,
            verify_cross_chip=True,
        )
        a1 = torch.from_numpy(p1.actions_norm)
        a2 = torch.from_numpy(p2.actions_norm)
        ar = ref["preds"][pname]["actions_norm"]
        rep = {
            "actions_norm_pcc": round(_pcc(a1, ar), 6),
            "actions_norm_max_diff": round(float((a1 - ar).abs().max().item()), 6),
            "det_max_diff": float((a1 - a2).abs().max().item()),
            "cross_chip_max_diff": float(max(p1.cross_chip_max_diff, p2.cross_chip_max_diff)),
            "tp_device_ms": round(p2.device_ms, 2),
            "tp_e2e_ms": round(p2.total_ms, 2),
            "ref_device_ms": round(float(ref["preds"][pname]["device_ms"]), 2),
            "ref_e2e_ms": round(float(ref["preds"][pname]["total_ms"]), 2),
        }
        preset_reports[pname] = rep
        print(
            f"[parity {pname:10s}] PCC={rep['actions_norm_pcc']:.6f} max_diff={rep['actions_norm_max_diff']:.6f} "
            f"det={rep['det_max_diff']:.6f} cross={rep['cross_chip_max_diff']:.6f} | "
            f"dev={rep['tp_device_ms']:.2f}ms (ref {rep['ref_device_ms']:.2f}ms) "
            f"e2e={rep['tp_e2e_ms']:.2f}ms (ref {rep['ref_e2e_ms']:.2f}ms)",
            flush=True,
        )

    # Run default idm_v4_a10 once more to inspect intermediate clean_tokens, KV caches, & xt_fut!
    model.reconfigure_runtime(num_steps=10, imagine_steps=4)
    p_def = model.predict(
        images=[frames_49[-1][0], frames_49[-1][1]],
        instruction=instruction,
        state=state,
        seed=1,
        already_observed=True,
        verify_cross_chip=True,
    )

    def gather_head_sharded(mesh_t: Any) -> torch.Tensor:
        shards = [ttnn.to_torch(d).to(torch.bfloat16) for d in ttnn.get_device_tensors(mesh_t)]
        return torch.cat(shards, dim=-1).contiguous()

    ct_shards = [ttnn.to_torch(d).to(torch.bfloat16)[: C.CLEAN_TOKENS, : C.V_HIDDEN] for d in ttnn.get_device_tensors(model.clean_tokens)]
    clean_pcc = round(_pcc(ct_shards[0], ref["clean_tokens"]), 6)
    clean_cross = float((ct_shards[0].float() - ct_shards[1].float()).abs().max().item())

    kv_cat = gather_head_sharded(model.vid_shared.k_v_all)
    vv_cat = gather_head_sharded(model.vid_shared.v_v_all)
    kac_cat = gather_head_sharded(model.vid_shared.k_ac_all)
    vac_cat = gather_head_sharded(model.vid_shared.v_ac_all)
    xt_s0 = ttnn.to_torch(ttnn.get_device_tensors(model.vid_shared.xt)[0]).float()[: C.FUTURE_TOKENS, : C.V_PATCH_DIM]

    interm = {
        "clean_tokens_pcc": clean_pcc,
        "clean_tokens_cross_max_diff": clean_cross,
        "k_v_all_pcc": round(_pcc(kv_cat, ref["k_v_all"]), 6),
        "v_v_all_pcc": round(_pcc(vv_cat, ref["v_v_all"]), 6),
        "k_ac_all_pcc": round(_pcc(kac_cat, ref["k_ac_all"]), 6),
        "v_ac_all_pcc": round(_pcc(vac_cat, ref["v_ac_all"]), 6),
        "xt_fut_pcc": round(_pcc(xt_s0, ref["xt_fut"]), 6),
    }
    print(f"[parity intermediates] {json.dumps(interm)}", flush=True)

    # Steady-state true E2E predict() latency (8 iters)
    e2e_lats, dev_lats, pre_lats, up_lats = [], [], [], []
    for _ in range(8):
        pp = model.predict(
            images=[frames_49[-1][0], frames_49[-1][1]],
            instruction=instruction,
            state=state,
            seed=1,
            already_observed=True,
        )
        e2e_lats.append(pp.total_ms)
        dev_lats.append(pp.device_ms)
        pre_lats.append(pp.preprocess_ms)
        up_lats.append(pp.upload_ms)

    e2e_steady = {
        "tp_dev_med_ms": round(float(np.median(dev_lats)), 2),
        "tp_e2e_med_ms": round(float(np.median(e2e_lats)), 2),
        "tp_pre_med_ms": round(float(np.median(pre_lats)), 2),
        "tp_up_med_ms": round(float(np.median(up_lats)), 2),
        "ref_dev_med_ms": round(float(ref["dev_med_ms"]), 2),
        "ref_e2e_med_ms": round(float(ref["e2e_med_ms"]), 2),
    }
    print(f"[steady E2E idm_v4_a10] {json.dumps(e2e_steady)}", flush=True)

    return {
        "presets": preset_reports,
        "intermediates": interm,
        "e2e_steady": e2e_steady,
        "ref_stage_bench": ref["stage_bench"],
        "ref_preset_bench": ref["preset_bench"],
        "ref_dram_bytes": int(ref["dram_bytes"]),
    }


def run_benchmarks(model: LongWAMTPMegakernel) -> Dict[str, Any]:
    stages = {}
    for tr in ("vae", "clean", "imagine", "action"):
        med, p10, p90 = model.benchmark_replay(num_steps=10, imagine_steps=4, trace_name=tr, n_warmup=3, n_iters=10)
        stages[tr] = {"median_ms": med, "p10_ms": p10, "p90_ms": p90}
        print(f"[stage] {tr:10s}: med={med:7.2f}ms p10={p10:7.2f}ms p90={p90:7.2f}ms", flush=True)

    presets = {}
    for pname, im_s, act_s in [("idm_v4_a10", 4, 10), ("idm_v0_a10", 0, 10), ("idm_v4_a4", 4, 4)]:
        med, p10, p90 = model.benchmark_replay(num_steps=act_s, imagine_steps=im_s, trace_name="full", n_warmup=3, n_iters=10)
        presets[pname] = {"median_ms": med, "p10_ms": p10, "p90_ms": p90}
        print(f"[preset] {pname:12s}: med={med:7.2f}ms p10={p10:7.2f}ms p90={p90:7.2f}ms", flush=True)

    return {"stages": stages, "presets": presets}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tp-size", type=int, default=2)
    p.add_argument("--weights", default=C.DEFAULT_DEMO_WEIGHTS_REPO)
    p.add_argument("--ref", default="/tmp/track2c_lw_tp23/ref_1chip.pt")
    p.add_argument("--out-json", default="/tmp/track2c_lw_tp23/results.json")
    p.add_argument("--demo-dir", default="/tmp/track2c_lw_tp23/demo")
    p.add_argument("--episodes-per-task", type=int, default=2)
    p.add_argument("--skip-libero", action="store_true")
    p.add_argument("--no-vae-tp", action="store_true")
    args = p.parse_args()

    model = LongWAMTPMegakernel.from_pretrained(
        args.weights,
        tp_size=args.tp_size,
        dispatch=os.environ.get("PI05_DISPATCH", "tensix"),
        num_steps=C.DEFAULT_NUM_STEPS,
        imagine_steps=C.DEFAULT_IMAGINE_STEPS,
        vae_tp=(False if args.no_vae_tp else (args.tp_size in (2, 4))),
        warmup=True,
    )
    try:
        info = model.info()
        print(f"[longwam_tp] Warmed up! info={json.dumps(info, indent=2)}", flush=True)

        cache_dir = os.environ.get("TT_METAL_CACHE", "/home/ttuser/experiments/tt-lerobot/.run/tt_metal_cache_tp23")
        elfs = check_all_elfs(cache_dir)

        parity = None
        if args.ref and Path(args.ref).exists():
            parity = verify_parity_and_determinism(model, args.ref)

        bench = run_benchmarks(model)

        manifest = None
        if not args.skip_libero:
            # Pre-encode all 10 LIBERO-Spatial task instructions once with UMT5-XXL on CPU, then unload!
            from libero.libero import benchmark

            suite = benchmark.get_benchmark_dict()["libero_spatial"]()
            for tid in range(10):
                model.text_cache.encode_task(str(suite.get_task(tid).language))
            model.text_cache.unload_encoder()
            print("[longwam_tp] Pre-encoded & cached all 10 LIBERO-Spatial UMT5 instructions.", flush=True)

            model.reconfigure_runtime(num_steps=C.DEFAULT_NUM_STEPS, imagine_steps=C.DEFAULT_IMAGINE_STEPS)

            demo_dir = Path(args.demo_dir)
            if demo_dir.exists():
                shutil.rmtree(demo_dir)
            demo_dir.mkdir(parents=True, exist_ok=True)

            e2e_all: List[float] = []
            dev_all: List[float] = []
            pre_all: List[float] = []
            up_all: List[float] = []

            def predict_chunk_fn(obs: Dict) -> Tuple[np.ndarray, float]:
                pred = model.predict(
                    images=[obs["agentview_rgb"], obs["wrist_rgb"]],
                    instruction=obs["instruction"],
                    state=obs["state"],
                    seed=C.DEFAULT_INFERENCE_SEED,
                    step_stride=C.N_ACTION_STEPS,
                )
                e2e_all.append(float(pred.total_ms))
                dev_all.append(float(pred.device_ms))
                pre_all.append(float(pred.preprocess_ms))
                up_all.append(float(pred.upload_ms))
                return pred.actions, pred.device_ms

            backend_stamp = (
                f"Blackhole 1x{args.tp_size} TP persistent ttnn.generic_op megakernel "
                f"(LW_VAE_ENC_TP + LW_CLEAN_PREFILL_TP{args.tp_size} + LW_VIDEO_IMAGINE_TP{args.tp_size} "
                f"+ LW_ACTION_LOOP_TP{args.tp_size}, 1 sealed Metal trace, grid={model.grid_x}x{model.grid_y}, "
                f"digest={model.kernel_digest})"
            )
            manifest = run_libero_spatial_closed_loop_demo(
                model_slug=f"longwam_tp{args.tp_size}",
                model_display=f"Long-WAM (IDM, TP={args.tp_size})",
                weights_repo=args.weights,
                backend_stamp=backend_stamp,
                predict_chunk_fn=predict_chunk_fn,
                output_demo_dir=demo_dir,
                task_ids=tuple(range(10)),
                episodes_per_task=args.episodes_per_task,
                n_action_steps=C.N_ACTION_STEPS,
                max_steps=220,
                record_task_ids=(0, 3, 5, 7),
                seed=1000,
                fps=20,
                reset_fn=model.reset,
            )
            e2e_arr = np.asarray(e2e_all, dtype=np.float64)
            dev_arr = np.asarray(dev_all, dtype=np.float64)
            pre_arr = np.asarray(pre_all, dtype=np.float64)
            up_arr = np.asarray(up_all, dtype=np.float64)
            manifest["device"] = (
                f"Tenstorrent Blackhole QuietBox 2 (1x{args.tp_size} p300x2, Chips 0-3, 11x10)"
                if args.tp_size == 4
                else f"Tenstorrent Blackhole QuietBox 2 Board B (1x{args.tp_size} p300c, Chips 2&3, 11x10)"
            )
            manifest["device_ms_median"] = round(float(np.median(dev_arr)), 2) if len(dev_arr) else 0.0
            manifest["device_ms_p10"] = round(float(np.percentile(dev_arr, 10)), 2) if len(dev_arr) else 0.0
            manifest["device_ms_p90"] = round(float(np.percentile(dev_arr, 90)), 2) if len(dev_arr) else 0.0
            manifest["e2e_ms_median"] = round(float(np.median(e2e_arr)), 2) if len(e2e_arr) else 0.0
            manifest["e2e_ms_p10"] = round(float(np.percentile(e2e_arr, 10)), 2) if len(e2e_arr) else 0.0
            manifest["e2e_ms_p90"] = round(float(np.percentile(e2e_arr, 90)), 2) if len(e2e_arr) else 0.0
            manifest["preprocess_ms_median"] = round(float(np.median(pre_arr)), 2) if len(pre_arr) else 0.0
            manifest["upload_ms_median"] = round(float(np.median(up_arr)), 2) if len(up_arr) else 0.0
            (demo_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
            print(
                f"[libero_spatial TP={args.tp_size}] DONE: {manifest['n_success']}/{manifest['n_episodes']} "
                f"({manifest['success_rate_pct']}%, CI95={manifest['wilson_ci95_pct']}) "
                f"device_ms={manifest['device_ms_median']}ms (p10={manifest['device_ms_p10']}, p90={manifest['device_ms_p90']}) "
                f"e2e_ms={manifest['e2e_ms_median']}ms (p10={manifest['e2e_ms_p10']}, p90={manifest['e2e_ms_p90']}) "
                f"[pre={manifest['preprocess_ms_median']}ms, up={manifest['upload_ms_median']}ms]",
                flush=True,
            )

        out = {
            "info": info,
            "elfs": elfs,
            "parity": parity,
            "benchmarks": bench,
            "libero_spatial": manifest,
        }
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out, indent=2))
        print(f"[longwam_tp] Saved results to {out_p}", flush=True)
    finally:
        model.close()


if __name__ == "__main__":
    main()
