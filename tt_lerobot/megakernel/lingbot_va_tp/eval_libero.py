"""Verification, preset benchmarking, ELF gate check, & 20-episode closed-loop ``libero_10`` eval for ``lingbot_va_tp``."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from tt_lerobot.megakernel.fabric_tp.mesh import check_mesh_elf_ring
from tt_lerobot.megakernel.lingbot_va import config as C
from tt_lerobot.megakernel.lingbot_va.eval_libero_and_publish import (
    run_libero_streaming_closed_loop_demo,
)
from .model import LingBotVATPMegakernel


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = float(af.norm() * bf.norm())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max().item()) == 0.0 else 0.0
    return float((af * bf).sum().item() / denom)


def verify_parity_and_determinism(
    model: LingBotVATPMegakernel,
    ref_path: str | Path,
) -> Dict[str, Any]:
    """Compare TP multi-chunk outputs (c0, c1, c2) & Cam-Parallel VAE against 1-chip reference + determinism check!"""
    ref = torch.load(str(ref_path), map_location="cpu", weights_only=False)
    instruction = ref["instruction"]
    img0 = ref["img0"]
    frames_c1 = ref["frames_c1"]
    frames_c2 = ref["frames_c2"]
    noises = ref["noises"]

    # 1. Standalone Cam-Parallel VAE parity + steady-state F=16 latency
    model.reset()
    vae_c0 = model.encode_frames_vae([img0]).clone()
    vae_c0_ms = model._last_vae_dev_ms
    vae_c1 = model.encode_frames_vae(frames_c1).clone()
    vae_c1_ms = model._last_vae_dev_ms
    vae_c2 = model.encode_frames_vae(frames_c2).clone()
    vae_c2_ms = model._last_vae_dev_ms

    vae_f16_lats = []
    for _ in range(8):
        _ = model.encode_frames_vae(frames_c2)
        vae_f16_lats.append(model._last_vae_dev_ms)
    vae_f16_med = round(float(np.median(vae_f16_lats)), 2)

    vae_metrics = {
        "c0_pcc": round(_pcc(vae_c0, ref["vae_c0"]), 6),
        "c0_max_diff": round(float((vae_c0 - ref["vae_c0"]).abs().max().item()), 6),
        "c1_pcc": round(_pcc(vae_c1, ref["vae_c1"]), 6),
        "c1_max_diff": round(float((vae_c1 - ref["vae_c1"]).abs().max().item()), 6),
        "c2_pcc": round(_pcc(vae_c2, ref["vae_c2"]), 6),
        "c2_max_diff": round(float((vae_c2 - ref["vae_c2"]).abs().max().item()), 6),
        "f1_dev_ms": round(vae_c0_ms, 2),
        "f12_dev_ms": round(vae_c1_ms, 2),
        "f16_dev_med_ms": vae_f16_med,
        "ref_f16_dev_med_ms": round(float(ref["vae_f16_med_ms"]), 2),
    }
    print(f"[parity VAE] {json.dumps(vae_metrics)}", flush=True)

    # 2. Full 3-chunk rollout (c0, c1, c2) with verify_cross_chip=True!
    def run_3chunks():
        model.reset()
        model.ensure_prompt_on_device(instruction)
        p0 = model.predict_chunk(
            images=list(img0), instruction=instruction,
            video_noise=noises["v0"], action_noise=noises["a0"],
            return_video=True, verify_cross_chip=True,
        )
        model._obs_buffer = list(frames_c1)
        p1 = model.predict_chunk(
            images=None, instruction=instruction,
            video_noise=noises["v1"], action_noise=noises["a1"],
            return_video=True, verify_cross_chip=True,
        )
        model._obs_buffer = list(frames_c2)
        p2 = model.predict_chunk(
            images=None, instruction=instruction,
            video_noise=noises["v2"], action_noise=noises["a2"],
            return_video=True, verify_cross_chip=True,
        )
        return [p0, p1, p2]

    run1 = run_3chunks()
    run2 = run_3chunks()

    chunk_reports = []
    for idx, (p, p_det, r) in enumerate(zip(run1, run2, ref["chunks"])):
        act_t = torch.from_numpy(p.actions_norm)
        act_det_t = torch.from_numpy(p_det.actions_norm)
        vid_t = p.video_latents
        vid_det_t = p_det.video_latents

        rep = {
            "chunk": f"c{idx}",
            "act_pcc": round(_pcc(act_t, r["actions_norm"]), 6),
            "act_max_diff": round(float((act_t - r["actions_norm"]).abs().max().item()), 6),
            "vid_pcc": round(_pcc(vid_t, r["video_latents"]), 6),
            "vid_max_diff": round(float((vid_t - r["video_latents"]).abs().max().item()), 6),
            "det_act_max_diff": float((act_t - act_det_t).abs().max().item()),
            "det_vid_max_diff": float((vid_t - vid_det_t).abs().max().item()),
            "tp_device_ms": round(p.device_ms, 2),
            "tp_vae_ms": round(p.vae_ms, 2),
            "tp_kv_commit_ms": round(p.kv_commit_ms, 2),
            "tp_video_ms": round(p.video_ms, 2),
            "tp_action_ms": round(p.action_ms, 2),
            "tp_e2e_ms": round(p.total_ms, 2),
            "ref_device_ms": round(float(r["device_ms"]), 2),
            "ref_e2e_ms": round(float(r["total_ms"]), 2),
        }
        chunk_reports.append(rep)
        print(
            f"[parity c{idx}] act_PCC={rep['act_pcc']:.6f} vid_PCC={rep['vid_pcc']:.6f} "
            f"det=({rep['det_act_max_diff']:.6f}, {rep['det_vid_max_diff']:.6f}) | "
            f"dev={rep['tp_device_ms']:.2f}ms (ref {rep['ref_device_ms']:.2f}ms) "
            f"e2e={rep['tp_e2e_ms']:.2f}ms (ref {rep['ref_e2e_ms']:.2f}ms)",
            flush=True,
        )

    return {"vae": vae_metrics, "chunks": chunk_reports, "ref_bench": ref["bench"]}


def run_benchmarks(model: LingBotVATPMegakernel) -> Dict[str, Any]:
    """Measure isolated stages and full preset trace replays at kv=14 and kv=79."""
    isolated = {}
    for label, stage, steps, kv in [
        ("vid_loop_v5_kv14", "vid_loop", 5, 14),
        ("vid_loop_v5_kv79", "vid_loop", 5, 79),
        ("act_loop_a10_kv15", "act_loop", 10, 15),
        ("act_loop_a10_kv80", "act_loop", 10, 80),
        ("vid_commit_kv14", "vid_commit", 1, 14),
        ("act_commit_kv15", "act_commit", 1, 15),
        ("vid_commit_kv79", "vid_commit", 1, 79),
        ("act_commit_kv80", "act_commit", 1, 80),
    ]:
        med, p10, p90 = model.benchmark_stage(stage, num_steps=steps, active_kv=kv, n_warmup=2, n_iters=6)
        isolated[label] = {"median_ms": med, "p10_ms": p10, "p90_ms": p90}
        print(f"[stage] {label:22s}: median={med:7.2f}ms p10={p10:7.2f}ms p90={p90:7.2f}ms", flush=True)

    presets = {}
    for pname, vs, as_, kv, inc_kv in [
        ("v5_a10_denoise_kv14", 5, 10, 14, False),
        ("v5_a10_full_chunk_kv14", 5, 10, 14, True),
        ("v5_a10_denoise_kv79", 5, 10, 79, False),
        ("v5_a10_full_chunk_kv79", 5, 10, 79, True),
        ("v20_a50_full_chunk_kv14", 20, 50, 14, True),
    ]:
        med, p10, p90 = model.benchmark_replay(
            num_video_steps=vs, num_action_steps=as_, active_kv=kv, include_kv_commit=inc_kv,
            n_warmup=2, n_iters=6 if vs <= 10 else 4,
        )
        presets[pname] = {"median_ms": med, "p10_ms": p10, "p90_ms": p90}
        print(f"[preset] {pname:24s}: median={med:7.2f}ms p10={p10:7.2f}ms p90={p90:7.2f}ms", flush=True)

    return {"isolated": isolated, "presets": presets}


def check_all_elfs(cache_dir: str | Path) -> Dict[str, Any]:
    """Measure 5-RISC ELF ring footprint (< 128 KiB gate) for BOTH DiT TP and VAE TP programs."""
    dit_elf = check_mesh_elf_ring(
        cache_dir, {"brisc": "lva_tp_brisc", "ncrisc": "lva_tp_ncrisc", "trisc": "lva_tp_trisc"}
    )
    vae_elf = check_mesh_elf_ring(
        cache_dir, {"brisc": "lva_tp_vae_brisc", "ncrisc": "lva_tp_vae_ncrisc", "trisc": "lva_tp_vae_trisc"}
    )
    print(f"[ELF DiT TP] {json.dumps(dit_elf)}", flush=True)
    print(f"[ELF VAE TP] {json.dumps(vae_elf)}", flush=True)
    return {"dit_tp": dit_elf, "vae_tp": vae_elf}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tp-size", type=int, default=2)
    p.add_argument("--weights", default=C.DEFAULT_DEMO_WEIGHTS_REPO)
    p.add_argument("--ref", default="/tmp/track2b_lva_tp23/ref_1chip.pt")
    p.add_argument("--out-json", default="/tmp/track2b_lva_tp23/results.json")
    p.add_argument("--demo-dir", default="/tmp/track2b_lva_tp23/demo")
    p.add_argument("--video-steps", type=int, default=5)
    p.add_argument("--action-steps", type=int, default=10)
    p.add_argument("--episodes-per-task", type=int, default=2)
    p.add_argument("--skip-libero", action="store_true")
    p.add_argument("--ar-fp32-video", action="store_true")
    p.add_argument("--ar-fp32-action", action="store_true")
    args = p.parse_args()

    model = LingBotVATPMegakernel.from_pretrained(
        args.weights,
        tp_size=args.tp_size,
        dispatch=os.environ.get("PI05_DISPATCH", "tensix"),
        num_video_steps=args.video_steps,
        num_action_steps=args.action_steps,
        ar_fp32_action=args.ar_fp32_action,
        ar_fp32_video=args.ar_fp32_video,
        load_frozen=True,
        warmup=True,
    )
    try:
        info = model.info()
        print(f"[lingbot_va_tp] Warmed up! info={json.dumps(info, indent=2)}", flush=True)

        cache_dir = os.environ.get("TT_METAL_CACHE", "/home/ttuser/experiments/tt-lerobot/.run/tt_metal_cache_tp23")
        elfs = check_all_elfs(cache_dir)

        parity = None
        if args.ref and Path(args.ref).exists():
            parity = verify_parity_and_determinism(model, args.ref)

        bench = run_benchmarks(model)

        # Restore runtime steps before LIBERO eval
        model.reconfigure_runtime(num_video_steps=args.video_steps, num_action_steps=args.action_steps)

        manifest = None
        if not args.skip_libero:
            demo_dir = Path(args.demo_dir)
            if demo_dir.exists():
                shutil.rmtree(demo_dir)
            demo_dir.mkdir(parents=True, exist_ok=True)
            backend_stamp = (
                f"Blackhole 1x{args.tp_size} TP persistent ttnn.generic_op megakernel "
                f"(Cam-Parallel LVA_TP_VAE_ENC + 4-stage TP={args.tp_size} Wan2.2-5B DiT, "
                f"in-kernel L1-to-L1 Fabric AllReduce, grid={model.grid_x}x{model.grid_y}, "
                f"v={args.video_steps}/a={args.action_steps}, digest={model.kernel_digest})"
            )
            manifest = run_libero_streaming_closed_loop_demo(
                model=model,
                suite_name="libero_10",
                model_slug=f"lingbot_va_tp{args.tp_size}",
                model_display=f"LingBot-VA (TP={args.tp_size})",
                weights_repo=args.weights,
                backend_stamp=backend_stamp,
                output_demo_dir=demo_dir,
                task_ids=tuple(range(10)),
                episodes_per_task=args.episodes_per_task,
                max_steps=520,
                record_task_ids=(0, 3, 5, 7),
                seed=1000,
                fps=20,
            )
            manifest["device"] = (
                f"Tenstorrent Blackhole QuietBox 2 (1x{args.tp_size} p300x2, Chips 0-3, 11x10)"
                if args.tp_size == 4
                else f"Tenstorrent Blackhole QuietBox 2 Board B (1x{args.tp_size} p300c, Chips 2&3, 11x10)"
            )
            (demo_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
            print(
                f"[libero_10 TP={args.tp_size}] DONE: {manifest['n_success']}/{manifest['n_episodes']} "
                f"({manifest['success_rate_pct']}%, CI95={manifest['wilson_ci95_pct']}) "
                f"dev_med={manifest['infer_ms_median']}ms ({manifest['amortized_ms_per_action']}ms/act) "
                f"e2e_med={manifest['e2e_ms_median']}ms ({manifest['amortized_e2e_ms_per_action']}ms/act) "
                f"vae_med={manifest['vae_ms_median']}ms",
                flush=True,
            )

        out = {
            "info": info,
            "elfs": elfs,
            "parity": parity,
            "benchmarks": bench,
            "libero_10": manifest,
        }
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out, indent=2))
        print(f"[lingbot_va_tp] Saved full results to {out_p}", flush=True)
    finally:
        model.close()


if __name__ == "__main__":
    main()
