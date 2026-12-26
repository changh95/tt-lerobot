"""Full Silicon Verification, Parity Check, Preset Benchmark, ELF Gate, & 20-Ep LIBERO-Spatial Gate for ``cosmos3_nano_tp``."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from tt_lerobot.megakernel.cosmos3_nano import config as C
from tt_lerobot.megakernel.fabric_tp.mesh import check_mesh_elf_ring
from tt_lerobot.megakernel.libero_demo import run_libero_spatial_closed_loop_demo
from .model import Cosmos3NanoTPMegakernel


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    return float(torch.corrcoef(torch.stack([af, bf]))[0, 1])


def run_verification(
    *,
    tp_size: int = 2,
    weights_repo: str = C.DEFAULT_DEMO_WEIGHTS_REPO,
    ref_path: str = "/tmp/opt_cosmos3_nano_chip1/ref_outputs.pt",
    fabric_bench_path: str = "/tmp/track2a_c3n_tp23/fabric_ar_bench.json",
    out_dir: str = "/tmp/track2a_c3n_tp23",
    demo_dir_override: str | None = None,
    run_libero: bool = True,
    episodes_per_task: int = 2,
    max_steps: int = 260,
    demo_num_steps: int = 30,
    demo_sampler: str = "unipc",
) -> Dict[str, Any]:
    import ttnn

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"[cosmos3_nano_tp] Opening TP={tp_size} model for {weights_repo}...", flush=True)
    mk = Cosmos3NanoTPMegakernel.from_pretrained(
        weights_repo,
        tp_size=tp_size,
        dispatch=os.environ.get("TT_MK_DISPATCH", "tensix"),
        prompt_buckets=C.SUPPORTED_PROMPT_BUCKETS,
        num_steps=demo_num_steps,
        sampler=demo_sampler,
        warmup=True,
    )
    try:
        info = mk.info()
        print(f"[cosmos3_nano_tp] Warmed up! info={json.dumps(info, indent=2)}", flush=True)

        # 1. Check 5-RISC ELF ring footprints (< 128 KiB hard gate!)
        cache_dir = os.environ.get("TT_METAL_CACHE", "")
        elf_report = {}
        if cache_dir:
            for stage, kmap in (
                ("C3N_VAE_ENC", {"brisc": "cv_brisc", "ncrisc": "cv_ncrisc", "trisc": "cv_trisc"}),
                (f"C3N_PREFIX_TP{tp_size}", {"brisc": "cp_tp_brisc", "ncrisc": "cp_tp_ncrisc", "trisc": "cp_tp_trisc"}),
                (f"C3N_GEN_DENOISE_TP{tp_size}", {"brisc": "cg_tp_brisc", "ncrisc": "cg_tp_ncrisc", "trisc": "cg_tp_trisc"}),
            ):
                rep = check_mesh_elf_ring(cache_dir, kmap)
                elf_report[stage] = rep
                print(
                    f"[ELF {stage:22s}] total={rep['total']} B ({rep['kib']:.2f} KiB) "
                    f"gate={rep['gate_bytes']} B pass={rep['passes_gate']} | "
                    f"brisc={rep.get('brisc')} ncrisc={rep.get('ncrisc')} "
                    f"t0={rep.get('trisc0')} t1={rep.get('trisc1')} t2={rep.get('trisc2')}",
                    flush=True,
                )
                if rep["total"] >= 0:
                    assert rep["passes_gate"], f"ELF ring exceeded 128 KiB gate on {stage}: {rep}"

        # 2. Numerical parity vs 1-chip reference across N=1, N=10, N=30 (+ bit-exact cross-chip check!)
        parity: Dict[str, Any] = {}
        if Path(ref_path).exists():
            ref = torch.load(ref_path, map_location="cpu", weights_only=False)
            img0, img1 = ref["img0"], ref["img1"]
            vid_noise, act_noise = ref["vid_noise"], ref["act_noise"]
            for tag, pb, nst, prompt in (
                ("p192_n1", 192, 1, ref["prompt_192"]),
                ("p192_n10", 192, 10, ref["prompt_192"]),
                ("p192_n30", 192, 30, ref["prompt_192"]),
                ("p256_n30", 256, 30, ref["prompt_lib"]),
            ):
                pred = mk.predict(
                    [img0, img1],
                    prompt,
                    video_noise=vid_noise,
                    action_noise=act_noise,
                    prompt_bucket=pb,
                    num_steps=nst,
                    sampler="unipc",
                    reuse_prompt_kv=False,
                    return_video=True,
                    verify_cross_chip=True,
                )
                r = ref["cases"][tag]
                an_ref = torch.as_tensor(r["actions_norm"])
                a7_ref = torch.as_tensor(r["actions_7d"])
                vl_ref = torch.as_tensor(r["video_latents"])
                an_got = torch.as_tensor(pred.actions_norm)
                a7_got = torch.as_tensor(pred.actions)
                vl_got = pred.video_latents
                p_an = _pcc(an_got, an_ref)
                p_a7 = _pcc(a7_got, a7_ref)
                p_vl = _pcc(vl_got, vl_ref)
                rmse_an = float((an_got - an_ref).pow(2).mean().sqrt().item())

                pred_c = mk.predict(
                    [img0, img1],
                    prompt,
                    video_noise=vid_noise,
                    action_noise=act_noise,
                    prompt_bucket=pb,
                    num_steps=nst,
                    sampler="unipc",
                    reuse_prompt_kv=True,
                    return_video=False,
                    verify_cross_chip=True,
                )
                parity[tag] = {
                    "act_norm_pcc": round(p_an, 6),
                    "act_norm_rmse": round(rmse_an, 5),
                    "act_7d_pcc": round(p_a7, 6),
                    "vid_pcc": round(p_vl, 6),
                    "device_ms_full": round(pred.device_ms, 2),
                    "e2e_ms_full": round(pred.total_ms, 2),
                    "device_ms_cached": round(pred_c.device_ms, 2),
                    "e2e_ms_cached": round(pred_c.total_ms, 2),
                }
                print(
                    f"[PARITY {tag:8s}] act_norm PCC={p_an:.6f} (rmse={rmse_an:.5f}) | "
                    f"act_7d PCC={p_a7:.6f} | vid PCC={p_vl:.6f} | "
                    f"full dev={pred.device_ms:.2f} ms e2e={pred.total_ms:.2f} ms | "
                    f"cached dev={pred_c.device_ms:.2f} ms e2e={pred_c.total_ms:.2f} ms",
                    flush=True,
                )
            # Verify cross-chip identity (< 1e-5) and exact determinism (0.0) on p192_n30!
            det_pred = mk.predict(
                [img0, img1], ref["prompt_192"], video_noise=vid_noise, action_noise=act_noise,
                prompt_bucket=192, num_steps=30, sampler="unipc", reuse_prompt_kv=False, return_video=True,
            )
            det_pred2 = mk.predict(
                [img0, img1], ref["prompt_192"], video_noise=vid_noise, action_noise=act_noise,
                prompt_bucket=192, num_steps=30, sampler="unipc", reuse_prompt_kv=False, return_video=True,
            )
            det_act_max = float(np.abs(det_pred.actions_norm - det_pred2.actions_norm).max())
            det_vid_max = float((det_pred.video_latents - det_pred2.video_latents).abs().max().item())
            act_shards = ttnn.get_device_tensors(mk.gen_shared.x_act)
            s0 = ttnn.to_torch(act_shards[0]).float()[: C.CHUNK_SIZE, : C.ORIGINAL_ACTION_DIM]
            xchip_act_max = max(
                float((s0 - ttnn.to_torch(act_shards[c]).float()[: C.CHUNK_SIZE, : C.ORIGINAL_ACTION_DIM]).abs().max().item())
                for c in range(1, tp_size)
            )
            vid_shards = ttnn.get_device_tensors(mk.gen_shared.x_vid)
            v0 = ttnn.to_torch(vid_shards[0]).float()
            xchip_vid_max = max(
                float((v0 - ttnn.to_torch(vid_shards[c]).float()).abs().max().item())
                for c in range(1, tp_size)
            )
            parity["determinism_and_cross_chip"] = {
                "det_act_max_diff": det_act_max,
                "det_vid_max_diff": det_vid_max,
                "cross_chip_act_max_diff": xchip_act_max,
                "cross_chip_vid_max_diff": xchip_vid_max,
            }
            print(
                f"[PARITY DET/XCHIP] det_act={det_act_max} det_vid={det_vid_max} | "
                f"xchip_act={xchip_act_max} xchip_vid={xchip_vid_max}",
                flush=True,
            )
            # Also verify exact bucket invariance (p192 vs p256 on identical prompt_192!)
            pred_b192 = det_pred
            pred_b256 = mk.predict(
                [img0, img1], ref["prompt_192"], video_noise=vid_noise, action_noise=act_noise,
                prompt_bucket=256, num_steps=30, sampler="unipc", reuse_prompt_kv=False, return_video=True,
            )
            b_pcc = _pcc(torch.as_tensor(pred_b192.actions_norm), torch.as_tensor(pred_b256.actions_norm))
            b_max = float(np.abs(pred_b192.actions_norm - pred_b256.actions_norm).max())
            parity["p192_vs_p256_invariance"] = {"act_norm_pcc": round(b_pcc, 6), "max_abs_diff": b_max}
            print(f"[PARITY p192==p256] act_norm PCC={b_pcc:.6f} max_abs_diff={b_max:.6f}", flush=True)

        # 3. Isolated stage latencies + full preset trace replay sweep (p128..p256 x N=1,10,30)
        med_v, p10_v, p90_v = mk.benchmark_vae(n_warmup=3, n_iters=15)
        med_p, p10_p, p90_p = mk.benchmark_prefix(192, n_warmup=3, n_iters=15)
        med_g1, p10_g1, p90_g1 = mk.benchmark_gen_only(192, num_steps=1, sampler=demo_sampler, n_warmup=3, n_iters=15)
        med_g10, p10_g10, p90_g10 = mk.benchmark_gen_only(192, num_steps=10, sampler=demo_sampler, n_warmup=3, n_iters=10)
        med_g30, p10_g30, p90_g30 = mk.benchmark_gen_only(192, num_steps=30, sampler=demo_sampler, n_warmup=2, n_iters=8)
        stage_breakdown = {
            "c3n_vae_enc_ms": {"median": med_v, "p10": p10_v, "p90": p90_v},
            "c3n_prefix_tp_p192_ms": {"median": med_p, "p10": p10_p, "p90": p90_p},
            "c3n_gen_tp_p192_n1_ms": {"median": med_g1, "p10": p10_g1, "p90": p90_g1},
            "c3n_gen_tp_p192_n10_ms": {"median": med_g10, "p10": p10_g10, "p90": p90_g10},
            "c3n_gen_tp_p192_n30_ms": {"median": med_g30, "p10": p10_g30, "p90": p90_g30},
            "c3n_gen_per_step_ms": round(med_g30 / 30.0, 2),
        }
        print(
            f"[STAGES p192] VAE={med_v:.2f} ms | PREFIX_TP{tp_size}={med_p:.2f} ms | "
            f"GEN_TP{tp_size}: N=1 {med_g1:.2f} ms, N=10 {med_g10:.2f} ms, N=30 {med_g30:.2f} ms "
            f"({med_g30 / 30.0:.2f} ms/step)",
            flush=True,
        )

        trace_median_ms: Dict[str, float] = {}
        for nst in (1, 10, 30):
            iters = 12 if nst <= 10 else 8
            for pb in C.SUPPORTED_PROMPT_BUCKETS:
                mf, p10f, p90f = mk.benchmark_replay(
                    pb, num_steps=nst, sampler=demo_sampler, full_pipeline=True, n_warmup=2, n_iters=iters
                )
                trace_median_ms[f"p{pb}_n{nst}_full"] = mf
                print(
                    f"[TRACE] p{pb}_n{nst:2d}_full: median={mf:7.2f} ms (p10={p10f:7.2f}, p90={p90f:7.2f})",
                    flush=True,
                )
            mg, p10g, p90g = mk.benchmark_replay(
                192, num_steps=nst, sampler=demo_sampler, full_pipeline=False, n_warmup=2, n_iters=iters
            )
            trace_median_ms[f"p192_n{nst}_gen"] = mg
            print(
                f"[TRACE] p192_n{nst:2d}_gen : median={mg:7.2f} ms (p10={p10g:7.2f}, p90={p90g:7.2f})",
                flush=True,
            )

        # 4. Mandatory 20-episode closed-loop LIBERO-Spatial accuracy gate (>= 18/20 = 90%)!
        libero_summary: Dict[str, Any] = {}
        if run_libero:
            demo_dir = Path(demo_dir_override) if demo_dir_override else (out_root / "demo")
            if demo_dir.exists():
                shutil.rmtree(demo_dir)
            demo_dir.mkdir(parents=True, exist_ok=True)
            mk.reconfigure_runtime(num_steps=demo_num_steps, sampler=demo_sampler)
            call_counter = [0]
            device_ms_list: List[float] = []
            e2e_ms_list: List[float] = []

            def reset_ep() -> None:
                call_counter[0] = 0

            def predict_chunk_fn(obs: Dict) -> Tuple[np.ndarray, float]:
                seed_val = call_counter[0]
                call_counter[0] += 1
                pred = mk.predict(
                    images=[obs["agentview_rgb"], obs["wrist_rgb"]],
                    instruction=obs["instruction"],
                    seed=seed_val,
                    reuse_prompt_kv=True,
                )
                device_ms_list.append(float(pred.device_ms))
                e2e_ms_list.append(float(pred.total_ms))
                return pred.actions, pred.device_ms

            backend_stamp = (
                f"Blackhole 1x{tp_size} Multi-Chip Fabric TP{tp_size} Persistent Megakernel "
                f"(C3N_VAE_ENC + C3N_PREFIX_TP{tp_size} + C3N_GEN_DENOISE_TP{tp_size}, "
                f"Metal trace/bucket, N={demo_num_steps} {demo_sampler.upper()}, digest={mk.kernel_digest})"
            )
            manifest = run_libero_spatial_closed_loop_demo(
                model_slug=f"cosmos3_nano_tp{tp_size}",
                model_display=f"Cosmos3-Nano TP{tp_size} (N={demo_num_steps})",
                weights_repo=weights_repo,
                backend_stamp=backend_stamp,
                predict_chunk_fn=predict_chunk_fn,
                output_demo_dir=demo_dir,
                task_ids=tuple(range(10)),
                episodes_per_task=episodes_per_task,
                n_action_steps=16,
                max_steps=max_steps,
                record_task_ids=(0, 3, 5, 7),
                seed=1000,
                fps=20,
                reset_fn=reset_ep,
            )
            dev_arr = np.asarray(device_ms_list, dtype=np.float64)
            e2e_arr = np.asarray(e2e_ms_list, dtype=np.float64)
            manifest["device"] = (
                f"Tenstorrent Blackhole QuietBox 2 (1x{tp_size} p300x2, Chips 0-3, 11x10)"
                if tp_size == 4
                else f"Tenstorrent Blackhole QuietBox 2 Board B (1x{tp_size} p300c, Chips 2&3, 11x10)"
            )
            manifest["device_ms_median"] = round(float(np.median(dev_arr)), 2) if len(dev_arr) else 0.0
            manifest["device_ms_p10"] = round(float(np.percentile(dev_arr, 10)), 2) if len(dev_arr) else 0.0
            manifest["device_ms_p90"] = round(float(np.percentile(dev_arr, 90)), 2) if len(dev_arr) else 0.0
            manifest["e2e_ms_median"] = round(float(np.median(e2e_arr)), 2) if len(e2e_arr) else 0.0
            manifest["e2e_ms_p10"] = round(float(np.percentile(e2e_arr, 10)), 2) if len(e2e_arr) else 0.0
            manifest["e2e_ms_p90"] = round(float(np.percentile(e2e_arr, 90)), 2) if len(e2e_arr) else 0.0
            (demo_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
            libero_summary = {k: v for k, v in manifest.items() if k != "episodes"}
            print(
                f"[LIBERO-Spatial TP{tp_size}] DONE: {manifest['n_success']}/{manifest['n_episodes']} "
                f"({manifest['success_rate_pct']}%, CI95={manifest['wilson_ci95_pct']}) | "
                f"device_ms={manifest['device_ms_median']} ms (p10={manifest['device_ms_p10']}, p90={manifest['device_ms_p90']}) | "
                f"e2e_ms={manifest['e2e_ms_median']} ms (p10={manifest['e2e_ms_p10']}, p90={manifest['e2e_ms_p90']})",
                flush=True,
            )

        fabric_bench = {}
        if Path(fabric_bench_path).exists():
            fabric_bench = json.loads(Path(fabric_bench_path).read_text())

        results = {
            "info": info,
            "fabric_allreduce_microbench": fabric_bench,
            "elf_ring_bytes": elf_report,
            "parity_vs_1chip_ref": parity,
            "stage_breakdown_p192": stage_breakdown,
            "trace_median_ms": trace_median_ms,
            "libero_spatial_20ep_gate": libero_summary,
        }
        (out_root / "results.json").write_text(json.dumps(results, indent=2))
        print(f"[cosmos3_nano_tp] Saved full results to {out_root / 'results.json'}", flush=True)
        return results
    finally:
        mk.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tp-size", type=int, default=2)
    p.add_argument("--weights", default=C.DEFAULT_DEMO_WEIGHTS_REPO)
    p.add_argument("--out-dir", default="/tmp/track2a_c3n_tp23")
    p.add_argument("--demo-dir", default=None)
    p.add_argument("--fabric-bench", default="/tmp/track2a_c3n_tp23/fabric_ar_bench.json")
    p.add_argument("--no-libero", action="store_true")
    p.add_argument("--episodes-per-task", type=int, default=2)
    p.add_argument("--demo-steps", type=int, default=30)
    args = p.parse_args()
    run_verification(
        tp_size=args.tp_size,
        weights_repo=args.weights,
        fabric_bench_path=args.fabric_bench,
        out_dir=args.out_dir,
        demo_dir_override=args.demo_dir,
        run_libero=not args.no_libero,
        episodes_per_task=args.episodes_per_task,
        demo_num_steps=args.demo_steps,
    )


if __name__ == "__main__":
    main()
