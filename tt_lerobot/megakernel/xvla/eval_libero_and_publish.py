"""End-to-end verification, preset benchmarking, 20-episode LIBERO-Spatial closed-loop gate, & HF staging.

Stages ``changh95/xvla-base-p150`` (push=False by default) and saves ``/tmp/opt_xvla_chip1/results.json``.
Uses exact X-VLA LIBERO absolute end-effector control (``robot.controller.use_delta = False`` after 10 settle steps,
``n_action_steps = 30``, ``max_steps = 280``).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import imageio
import numpy as np
import torch

from tt_lerobot.megakernel.common import wilson_ci95
from tt_lerobot.megakernel.hf_package import HFPackageSpec, build_and_upload_hf_package
from tt_lerobot.megakernel.libero_demo import EpisodeDemoResult, _draw_caption_bar, _make_poster_grid
from tt_lerobot.megakernel.xvla.model import XVLAMegakernel


def run_libero_spatial_absolute_eval(
    *,
    model_slug: str,
    model_display: str,
    weights_repo: str,
    backend_stamp: str,
    predict_chunk_fn: Callable[[Dict[str, Any]], Tuple[np.ndarray, float, float]],
    output_demo_dir: str | Path,
    task_ids: Sequence[int] = tuple(range(10)),
    episodes_per_task: int = 2,
    n_action_steps: int = 30,
    max_steps: int = 280,
    record_task_ids: Sequence[int] = (0, 3, 5, 7),
    seed: int = 1000,
    fps: int = 20,
    reset_fn: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Closed-loop LIBERO-Spatial MuJoCo evaluation with absolute control (exact LeRobot XVLA convention)."""
    os.environ["MUJOCO_GL"] = "egl"
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle

    out_dir = Path(output_demo_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    results: List[EpisodeDemoResult] = []
    all_dev_ms: List[float] = []
    all_e2e_ms: List[float] = []
    showcase_clips: List[List[np.ndarray]] = []
    poster_frames: List[Tuple[str, np.ndarray]] = []
    record_set = set(int(x) for x in record_task_ids)

    t_wall0 = time.perf_counter()

    for tid in task_ids:
        task = suite.get_task(int(tid))
        bddl_path = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        init_states = suite.get_task_init_states(int(tid))
        instruction = str(task.language)

        env = OffScreenRenderEnv(bddl_file_name=bddl_path, camera_heights=256, camera_widths=256)
        try:
            for ep in range(int(episodes_per_task)):
                if reset_fn is not None:
                    reset_fn()
                env.seed(int(seed + tid * 100 + ep))
                env.reset()
                obs = env.set_init_state(init_states[ep % len(init_states)])

                # 10 dummy settle steps in default delta mode, then switch controller to absolute!
                for robot in env.env.robots:
                    robot.controller.use_delta = True
                dummy_act = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
                for _ in range(10):
                    obs, _, _, _ = env.step(dummy_act)
                for robot in env.env.robots:
                    robot.controller.use_delta = False

                should_record = (int(tid) in record_set) and (ep == 0)
                rec_frames: List[np.ndarray] = []
                ep_dev: List[float] = []
                ep_e2e: List[float] = []
                action_queue: List[np.ndarray] = []
                success = False
                step = 0

                while step < max_steps:
                    agent_rgb = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist_rgb = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
                    eef_aa = np.asarray(quat2axisangle(obs["robot0_eef_quat"]), dtype=np.float32)
                    grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)
                    state = np.concatenate([eef_pos, eef_aa, grip], axis=0).astype(np.float32)

                    if not action_queue:
                        chunk, dev_ms, e2e_ms = predict_chunk_fn(
                            {
                                "agentview_rgb": agent_rgb,
                                "wrist_rgb": wrist_rgb,
                                "state": state,
                                "instruction": instruction,
                                "raw_obs": obs,
                            }
                        )
                        ep_dev.append(float(dev_ms))
                        ep_e2e.append(float(e2e_ms))
                        all_dev_ms.append(float(dev_ms))
                        all_e2e_ms.append(float(e2e_ms))
                        n_take = min(int(n_action_steps), int(chunk.shape[0]))
                        for k in range(n_take):
                            action_queue.append(np.asarray(chunk[k, :7], dtype=np.float64))

                    act = action_queue.pop(0)
                    obs, reward, done, _ = env.step(act)
                    step += 1

                    if should_record:
                        med_ms = float(np.median(ep_dev)) if ep_dev else 0.0
                        top = f"{model_display} on Blackhole | T{tid} | {med_ms:.1f} ms/call"
                        bot = f"{instruction[:48]} | step {step}" + (" | SUCCESS" if (done or reward >= 1.0) else "")
                        rec_frames.append(_draw_caption_bar(agent_rgb, top, bot, success=bool(done or reward >= 1.0)))

                    if bool(done) or float(reward) >= 1.0:
                        success = True
                        if should_record and rec_frames:
                            for _ in range(fps // 2):
                                rec_frames.append(rec_frames[-1])
                        break

                vid_rel = None
                poster_fr = None
                if should_record and rec_frames:
                    vid_name = f"{model_slug}_tt_libero_spatial_t{tid}_i{ep}.mp4"
                    imageio.mimsave(str(out_dir / vid_name), rec_frames, fps=fps, codec="libx264", quality=7)
                    vid_rel = vid_name
                    poster_fr = rec_frames[min(len(rec_frames) - 1, len(rec_frames) * 2 // 3)]
                    showcase_clips.append(rec_frames)
                    poster_frames.append((f"T{tid}", poster_fr))

                results.append(
                    EpisodeDemoResult(
                        task_id=int(tid),
                        episode_idx=int(ep),
                        task_name=str(task.name),
                        instruction=instruction,
                        success=success,
                        steps=step,
                        n_policy_calls=len(ep_dev),
                        call_latencies_ms=ep_dev,
                        video_path=vid_rel,
                        poster_frame=poster_fr,
                    )
                )
                print(
                    f"[libero_spatial | {model_slug}] task={tid:2d} ep={ep} "
                    f"success={int(success)} steps={step:3d} calls={len(ep_dev):2d} "
                    f"dev_ms={float(np.median(ep_dev)) if ep_dev else 0:.2f} "
                    f"e2e_ms={float(np.median(ep_e2e)) if ep_e2e else 0:.2f} | {instruction[:48]}",
                    flush=True,
                )
        finally:
            env.close()

    reel_name = f"{model_slug}_libero_spatial.mp4"
    poster_name = f"{model_slug}_libero_spatial_poster.png"
    if showcase_clips:
        combined: List[np.ndarray] = []
        for clip in showcase_clips:
            combined.extend(clip)
        imageio.mimsave(str(out_dir / reel_name), combined, fps=fps, codec="libx264", quality=7)
        _make_poster_grid(poster_frames, out_dir / poster_name)

    n_total = len(results)
    n_succ = sum(1 for r in results if r.success)
    ci_lo, ci_hi = wilson_ci95(n_succ, n_total)
    steady_dev = all_dev_ms[2:] if len(all_dev_ms) > 4 else all_dev_ms
    steady_e2e = all_e2e_ms[2:] if len(all_e2e_ms) > 4 else all_e2e_ms
    arr_d = np.asarray(steady_dev, dtype=np.float64) if steady_dev else np.array([0.0])
    arr_e = np.asarray(steady_e2e, dtype=np.float64) if steady_e2e else np.array([0.0])

    manifest: Dict[str, Any] = {
        "model": model_display,
        "model_slug": model_slug,
        "weights_repo": weights_repo,
        "device": "Tenstorrent Blackhole QuietBox 2 (1 chip, 11x10 scalable grid)",
        "backend": backend_stamp,
        "suite": "libero_spatial",
        "control_mode": "absolute",
        "n_tasks": len(task_ids),
        "episodes_per_task": int(episodes_per_task),
        "n_episodes": n_total,
        "n_success": n_succ,
        "success_rate_pct": round(100.0 * n_succ / max(1, n_total), 2),
        "wilson_ci95_pct": [ci_lo, ci_hi],
        "n_action_steps": int(n_action_steps),
        "max_steps": int(max_steps),
        "policy_calls_total": len(all_dev_ms),
        "infer_ms_median": round(float(np.median(arr_d)), 2),
        "infer_ms_p10": round(float(np.percentile(arr_d, 10)), 2),
        "infer_ms_p90": round(float(np.percentile(arr_d, 90)), 2),
        "infer_ms_mean": round(float(np.mean(arr_d)), 2),
        "infer_ms_max": round(float(np.max(arr_d)), 2),
        "e2e_ms_median": round(float(np.median(arr_e)), 2),
        "e2e_ms_p10": round(float(np.percentile(arr_e, 10)), 2),
        "e2e_ms_p90": round(float(np.percentile(arr_e, 90)), 2),
        "e2e_ms_mean": round(float(np.mean(arr_e)), 2),
        "total_eval_wall_s": round(time.perf_counter() - t_wall0, 2),
        "showcase_video": reel_name if showcase_clips else None,
        "poster_image": poster_name if showcase_clips else None,
        "episodes": [
            {
                "task_id": r.task_id,
                "episode_idx": r.episode_idx,
                "task_name": r.task_name,
                "instruction": r.instruction,
                "success": r.success,
                "steps": r.steps,
                "n_policy_calls": r.n_policy_calls,
                "median_ms": round(float(np.median(r.call_latencies_ms)), 2) if r.call_latencies_ms else 0.0,
                "video": r.video_path,
            }
            for r in results
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def run_all(
    *,
    weights_repo: str = "lerobot/xvla-libero",
    stage_dir: str = "/tmp/opt_xvla_chip1/hf_stage",
    results_json: str = "/tmp/opt_xvla_chip1/results.json",
    hf_repo: str = "changh95/xvla-base-p150",
    episodes_per_task: int = 2,
    push: bool = False,
    mm_fidelity: int = 2,
    att_fidelity: int = 2,
    prompt_buckets: Sequence[int] = (32, 50, 64),
) -> Dict[str, Any]:
    demo_work_dir = Path("/tmp/opt_xvla_chip1/demo_work")
    if demo_work_dir.exists():
        shutil.rmtree(demo_work_dir)
    demo_work_dir.mkdir(parents=True, exist_ok=True)

    print(f"[xvla] Loading {weights_repo} onto Blackhole (mm_fid={mm_fidelity}, att_fid={att_fidelity})...", flush=True)
    model = XVLAMegakernel.from_pretrained(
        weights_repo,
        device_id=0,
        dispatch=os.environ.get("TT_MK_DISPATCH", os.environ.get("PI05_DISPATCH", "tensix")),
        prompt_buckets=prompt_buckets,
        num_steps=10,
        mm_fidelity=mm_fidelity,
        att_fidelity=att_fidelity,
        warmup=True,
    )
    try:
        print(f"[xvla] Warmed up! info={json.dumps(model.info(), indent=2)}", flush=True)

        # 1. Verify golden E2E parity if ref_golden.pt exists
        import ttnn

        parity: Dict[str, Any] = {}
        ref_path = Path("/tmp/opt_xvla_chip1/ref_golden.pt")
        if ref_path.exists():
            ref = torch.load(str(ref_path), map_location="cpu", weights_only=False)
            for n_steps, rkey in ((10, "act_n10"), (5, "act_n5"), (1, "act_n1")):
                pred = model.predict(
                    images=[ref["agentview_rgb"], ref["wrist_rgb"]],
                    instruction=str(ref["instruction"]),
                    state=ref["state8"],
                    noise=ref["noise"][0],
                    prompt_bucket=50,
                    num_steps=n_steps,
                    domain_id=int(ref["domain_id"]),
                )
                r20 = ref[rkey][0].float()
                o20 = torch.from_numpy(pred.actions_20d).float()
                pcc20 = float(torch.corrcoef(torch.stack([o20.flatten(), r20.flatten()]))[0, 1].item())
                max20 = float((o20 - r20).abs().max().item())
                rec = {"pcc_20d": round(pcc20, 6), "max_abs_20d": round(max20, 5)}
                if n_steps == 10:
                    o1 = ttnn.to_torch(model.d_img_feats).float()
                    mmp_got = torch.stack([o1[0:50], o1[64:114]], dim=0)
                    mmp_ref = ref["mmp_out"].float()
                    rec["stage1_mmp_pcc"] = round(
                        float(torch.corrcoef(torch.stack([mmp_got.flatten(), mmp_ref.flatten()]))[0, 1].item()), 6
                    )
                    if "vlm_features" in ref and "aux_visual_inputs" in ref:
                        o2 = ttnn.to_torch(model.d_x_ctx[50]).float()
                        w = model.weights
                        vlm_ref = ref["vlm_features"][0].float() @ w.vlm_proj_w.float() + w.vlm_proj_b.float()
                        aux_ref = ref["aux_visual_inputs"][0, :64].float() @ w.aux_proj_w.float() + w.aux_proj_b.float()
                        x2_ref = torch.cat(
                            [
                                vlm_ref[:50] + w.spt_pos_emb[30:80].float(),
                                vlm_ref[50:100] + w.spt_pos_emb[80:130].float(),
                                aux_ref + w.spt_pos_emb[130:194].float(),
                            ],
                            dim=0,
                        )
                        x2_got = torch.cat([o2[0:50], o2[64:114], o2[128:192]], dim=0)
                        rec["stage2_xctx_pcc"] = round(
                            float(torch.corrcoef(torch.stack([x2_got.flatten(), x2_ref.flatten()]))[0, 1].item()), 6
                        )
                    if "act_7d_n10" in ref:
                        from scipy.spatial.transform import Rotation

                        r7 = torch.as_tensor(ref["act_7d_n10"], dtype=torch.float32)
                        o7 = torch.from_numpy(pred.actions_7d).float()
                        rec["pcc_7d"] = round(float(torch.corrcoef(torch.stack([o7.flatten(), r7.flatten()]))[0, 1].item()), 6)
                        rec["max_abs_7d"] = round(float((o7 - r7).abs().max().item()), 5)
                        rec["pos_max_abs_7d"] = round(float((o7[:, :3] - r7[:, :3]).abs().max().item()), 6)
                        r_ref = Rotation.from_rotvec(r7[:, 3:6].numpy())
                        r_got = Rotation.from_rotvec(o7[:, 3:6].numpy())
                        ang_deg = (r_ref.inv() * r_got).magnitude() * (180.0 / np.pi)
                        rec["max_rot_deg_7d"] = round(float(np.max(ang_deg)), 4)
                        rec["grip_exact_match_7d"] = bool(torch.equal(o7[:, 6], r7[:, 6]))
                parity[f"n{n_steps}"] = rec
                print(f"[parity N={n_steps:2d}] {rec}", flush=True)

        # 2. Measure preset replay latencies across prompt buckets and N in {1, 5, 10}
        preset_latencies: List[Tuple[str, float, float, float]] = []
        for n_steps in (1, 5, 10):
            model.reconfigure_runtime(num_steps=n_steps)
            for pb in prompt_buckets:
                med, p10, p90 = model.benchmark_replay(pb, n_warmup=5, n_iters=25)
                name = f"c2_v4_l{pb}_n{n_steps}"
                preset_latencies.append((name, med, p10, p90))
                print(f"[preset] {name:16s}: median={med:.2f} ms  p10={p10:.2f} ms  p90={p90:.2f} ms", flush=True)

        # Measure isolated stage latencies (N=10 and N=1 for Stage 3) cleanly via temporary traces
        isolated_ms: Dict[str, float] = {}
        pb_ref = 50 if 50 in model.presets else prompt_buckets[0]
        model.reconfigure_runtime(num_steps=10, domain_id=model.weights.default_domain_id)
        for sname, sfn in [
            ("stage1_vision_ms", lambda: model.vision_prog.run(in_im2col=model.d_im2col, out_img_feats=model.d_img_feats)),
            (
                "stage2_prefix_ms",
                lambda: model.prefix_progs[pb_ref].run(
                    img_feats=model.d_img_feats,
                    txt_emb=model.d_txt[pb_ref],
                    spt_pos_dyn=model.d_spt_pos[pb_ref],
                    x_ctx=model.d_x_ctx[pb_ref],
                    bart_msk=model.d_bart_msk[pb_ref],
                ),
            ),
            (
                "stage3_action_n10_ms",
                lambda: model.action_progs[pb_ref].run(
                    noise=model.d_noise,
                    proprio=model.d_proprio,
                    x_ctx=model.d_x_ctx[pb_ref],
                    out=model.d_out,
                    msk=model.d_spt_msk[pb_ref],
                ),
            ),
        ]:
            t_id = ttnn.begin_trace_capture(model.device, cq_id=0)
            sfn()
            ttnn.end_trace_capture(model.device, t_id, cq_id=0)
            ttnn.synchronize_device(model.device)
            for _ in range(3):
                ttnn.execute_trace(model.device, t_id, cq_id=0, blocking=True)
            ts0 = time.perf_counter()
            for _ in range(20):
                ttnn.execute_trace(model.device, t_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(model.device)
            isolated_ms[sname] = round((time.perf_counter() - ts0) * 1e3 / 20, 3)
            if sname == "stage3_action_n10_ms":
                model.reconfigure_runtime(num_steps=1)
                for _ in range(3):
                    ttnn.execute_trace(model.device, t_id, cq_id=0, blocking=True)
                ts1 = time.perf_counter()
                for _ in range(20):
                    ttnn.execute_trace(model.device, t_id, cq_id=0, blocking=False)
                ttnn.synchronize_device(model.device)
                isolated_ms["stage3_action_n1_ms"] = round((time.perf_counter() - ts1) * 1e3 / 20, 3)
            ttnn.release_trace(model.device, t_id)
        print(f"[isolated stages] {isolated_ms}", flush=True)

        # Measure exact 5-RISC ELF ring footprints from TT_METAL_CACHE
        elf_rings: Dict[str, Any] = {}
        cache_root = os.environ.get("TT_METAL_CACHE", "")
        if cache_root:
            for sname, pref in (("stage1_vision", "xv"), ("stage2_prefix", "xp"), ("stage3_action", "xa")):
                parts: Dict[str, int] = {}
                for role, subs in (("brisc", ("brisc",)), ("ncrisc", ("ncrisc",)), ("trisc", ("trisc0", "trisc1", "trisc2"))):
                    for sub in subs:
                        elfs = sorted(
                            glob.glob(f"{cache_root}/**/kernels/{pref}_{role}/*/{sub}/{sub}.elf", recursive=True),
                            key=os.path.getmtime,
                            reverse=True,
                        )
                        if elfs:
                            sz_line = subprocess.check_output(["size", elfs[0]], text=True).splitlines()[-1].split()
                            parts[sub] = int(sz_line[0]) + int(sz_line[1]) + int(sz_line[2])
                tot_b = sum(parts.values())
                elf_rings[sname] = {
                    "total_bytes": tot_b,
                    "total_kib": round(tot_b / 1024.0, 2),
                    "under_128kib": (len(parts) == 5) and (tot_b < 131_072),
                    "parts": parts,
                }
        print(f"[elf rings] {json.dumps(elf_rings)}", flush=True)

        model.reconfigure_runtime(num_steps=10, domain_id=model.weights.default_domain_id)

        # 3. 20-episode closed-loop LIBERO-Spatial MuJoCo accuracy gate!
        call_counter = [0]

        def reset_ep() -> None:
            call_counter[0] = 0

        def predict_chunk_fn(obs: Dict[str, Any]) -> Tuple[np.ndarray, float, float]:
            seed_val = call_counter[0]
            call_counter[0] += 1
            pred = model.predict(
                images=[obs["agentview_rgb"], obs["wrist_rgb"]],
                instruction=obs["instruction"],
                state=obs["state"],
                seed=seed_val,
                prompt_bucket=50,
            )
            return pred.actions_7d, pred.device_ms, pred.total_ms

        backend_stamp = (
            f"Blackhole 3-stage persistent ttnn.generic_op megakernel "
            f"(XVLA_VISION + XVLA_PREFIX + XVLA_ACTION_LOOP, 1 Metal trace/bucket, "
            f"grid={model.grid_x}x{model.grid_y}, fid={mm_fidelity}/{att_fidelity}, "
            f"digest={model.kernel_digest})"
        )
        manifest = run_libero_spatial_absolute_eval(
            model_slug="xvla",
            model_display="X-VLA",
            weights_repo=weights_repo,
            backend_stamp=backend_stamp,
            predict_chunk_fn=predict_chunk_fn,
            output_demo_dir=demo_work_dir,
            task_ids=tuple(range(10)),
            episodes_per_task=episodes_per_task,
            n_action_steps=30,
            max_steps=280,
            record_task_ids=(0, 3, 5, 7),
            seed=1000,
            fps=20,
            reset_fn=reset_ep,
        )
        print(
            f"[libero_spatial] DONE: {manifest['n_success']}/{manifest['n_episodes']} "
            f"({manifest['success_rate_pct']}%, CI95={manifest['wilson_ci95_pct']}) | "
            f"device_ms={manifest['infer_ms_median']} ms (p10={manifest['infer_ms_p10']}, p90={manifest['infer_ms_p90']}) | "
            f"e2e_ms={manifest['e2e_ms_median']} ms (p10={manifest['e2e_ms_p10']}, p90={manifest['e2e_ms_p90']})",
            flush=True,
        )

        # 4. Stage HF package (push=False by default!)
        xvla_pkg_dir = Path(__file__).resolve().parent
        common_py = xvla_pkg_dir.parent / "common.py"
        spec = HFPackageSpec(
            hf_repo=hf_repo,
            model_name="xvla-base-p150",
            model_display="X-VLA",
            model_family_tag="vla",
            base_weights_repo="lerobot/xvla-base",
            demo_weights_repo=weights_repo,
            license_name="apache-2.0",
            paper_arxiv="2510.10274",
            stages_summary=[
                (
                    "Stage 1 (`XVLA_VISION`)",
                    "100% on-device 4-stage Florence-2 DaViT (`56->28->14->7`, `256->512->1024->2048`, `depths=[1,1,9,1]`, pure-FPU associative-shift `3x3` dwconv & `s2` downsamplers, single-pass `12x12` WindowAttn & `[32,32]` ChannelAttn, 8-bank `bfloat8_b`, 1.00x W & X reads) + MultiModalProjector (`7x7 -> [mean, 49] -> 1024`) in Row-Aligned `TILE_LAYOUT`.",
                ),
                (
                    "Stage 2 (`XVLA_PREFIX`)",
                    "Zero-barrier 12L Post-LN Florence-2 BART Encoder (`H=1024`, `NH=16`, `FF=4096`, 8-bank `bfloat8_b`, single-pass FlashAttn, 4-way tree LN) + fused `vlm_proj` + `aux_visual_proj` + SoftPromptedTransformer `pos_emb` writing directly to `x_ctx`.",
                ),
                (
                    "Stage 3 (`XVLA_ACTION_LOOP`)",
                    "Zero-barrier 24L Pre-LN SoftPromptedTransformer x runtime `N=1..16` Euler flow-matching steps via fixed 256B DRAM `ctrl_buf` (0.00% 8-bank `bfloat8_b` imbalance, permanent L1 fp32 residual & context, 4-way parallel 64-core FlashAttn, 4-way ROW_MOP tree LN, zero-recapture `num_steps` & `domain_id` switching).",
                ),
            ],
            compiled_params=[
                ("worker_grid", "TT_MK_DISPATCH / PI05_DISPATCH", "`11x10` (tensix scalable) or `12x10` (eth)", f"{model.grid_x}x{model.grid_y}"),
                ("num_cameras", "num_cameras", "1..4", str(model.num_cameras)),
                ("num_views", "num_views", "num_cameras..4", str(model.num_views)),
                ("prompt_bucket", "prompt_buckets", "{32, 50, 64}", str(tuple(prompt_buckets))),
                ("mm_fidelity", "XVLA_MM_FID", "HiFi2 (2) / HiFi3 (3)", str(mm_fidelity)),
                ("att_fidelity", "XVLA_ATT_FID", "HiFi2 (2) / HiFi3 (3)", str(att_fidelity)),
            ],
            runtime_params=[
                ("num_steps", "num_steps (256B DRAM ctrl_buf, zero recapture)", "1..16", "10"),
                ("domain_id", "domain_id (fixed-address domain weights & soft prompts, zero recapture)", "0..29", str(model.weights.default_domain_id)),
                ("prompt_bucket", "prompt_bucket (per-request trace select)", "{32, 50, 64}", "50"),
                ("images", "images (fixed-address conv0 im2col)", "num_cameras RGB frames", "required"),
                ("instruction", "instruction (cached BART embed lookup)", "natural language", "required"),
                ("state", "state (8-D LIBERO or 20-D EE6D proprio)", "float[8|20]", "required"),
                ("seed", "seed (fixed-address fp32 noise)", "int", "0"),
            ],
            preset_latencies=preset_latencies,
            kernel_digest=model.kernel_digest,
            demo_manifest=manifest,
            code_sources=[
                (xvla_pkg_dir / "kernels", "tt_lerobot/megakernel/xvla/kernels"),
                (xvla_pkg_dir / "__init__.py", "tt_lerobot/megakernel/xvla/__init__.py"),
                (xvla_pkg_dir / "config.py", "tt_lerobot/megakernel/xvla/config.py"),
                (xvla_pkg_dir / "weights.py", "tt_lerobot/megakernel/xvla/weights.py"),
                (xvla_pkg_dir / "vision_program.py", "tt_lerobot/megakernel/xvla/vision_program.py"),
                (xvla_pkg_dir / "prefix_program.py", "tt_lerobot/megakernel/xvla/prefix_program.py"),
                (xvla_pkg_dir / "action_program.py", "tt_lerobot/megakernel/xvla/action_program.py"),
                (xvla_pkg_dir / "model.py", "tt_lerobot/megakernel/xvla/model.py"),
                (xvla_pkg_dir / "eval_libero_and_publish.py", "tt_lerobot/megakernel/xvla/eval_libero_and_publish.py"),
                (xvla_pkg_dir / "server.py", "server/app.py"),
                (xvla_pkg_dir.parent / "__init__.py", "tt_lerobot/megakernel/__init__.py"),
                (common_py, "tt_lerobot/megakernel/common.py"),
            ],
            demo_dir=demo_work_dir,
        )
        build_and_upload_hf_package(spec, stage_dir=stage_dir, push=push)

        summary = {
            "model": "xvla-base-p150",
            "weights_repo": weights_repo,
            "baseline_hybrid_ms": 5056.0,
            "info": model.info(),
            "isolated_stage_ms": isolated_ms,
            "elf_rings": elf_rings,
            "parity": parity,
            "preset_latencies": [
                {"preset": n, "median_ms": round(m, 3), "p10_ms": round(p10, 3), "p90_ms": round(p90, 3)}
                for (n, m, p10, p90) in preset_latencies
            ],
            "libero_spatial": manifest,
            "stage_dir": str(stage_dir),
            "pushed": bool(push),
        }
        Path(results_json).parent.mkdir(parents=True, exist_ok=True)
        Path(results_json).write_text(json.dumps(summary, indent=2))
        print(f"[xvla] Saved summary to {results_json}!", flush=True)
        return summary
    finally:
        model.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="lerobot/xvla-libero")
    ap.add_argument("--stage-dir", default="/tmp/opt_xvla_chip1/hf_stage")
    ap.add_argument("--results-json", default="/tmp/opt_xvla_chip1/results.json")
    ap.add_argument("--hf-repo", default="changh95/xvla-base-p150")
    ap.add_argument("--episodes-per-task", type=int, default=2)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--mm-fidelity", type=int, default=2)
    ap.add_argument("--att-fidelity", type=int, default=2)
    ap.add_argument("--prompt-buckets", default="32,50,64")
    args = ap.parse_args()
    buckets = tuple(int(x.strip()) for x in args.prompt_buckets.split(",") if x.strip())
    run_all(
        weights_repo=args.weights,
        stage_dir=args.stage_dir,
        results_json=args.results_json,
        hf_repo=args.hf_repo,
        episodes_per_task=args.episodes_per_task,
        push=args.push,
        mm_fidelity=args.mm_fidelity,
        att_fidelity=args.att_fidelity,
        prompt_buckets=buckets,
    )


if __name__ == "__main__":
    main()
