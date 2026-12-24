"""Preset benchmarking, 20-episode LIBERO-Long (``libero_10``) closed-loop MuJoCo demo, & HF publish.

Publishes ``changh95/lingbot-va-base-p150`` matching ``changh95/pi05-base-p150`` and ``changh95/dm05-base-p150``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tt_lerobot.megakernel.common import wilson_ci95
from tt_lerobot.megakernel.hf_package import HFPackageSpec, build_and_upload_hf_package
from tt_lerobot.megakernel.lingbot_va.model import LingBotVAMegakernel


@dataclass
class _EpisodeResult:
    task_id: int
    episode_idx: int
    task_name: str
    instruction: str
    success: bool
    steps: int
    n_policy_calls: int
    call_latencies_ms: List[float]
    e2e_latencies_ms: List[float]
    vae_latencies_ms: List[float]
    video_path: Optional[str] = None
    poster_frame: Optional[np.ndarray] = None


def _draw_caption_bar(frame: np.ndarray, top_text: str, bottom_text: str, success: bool = False) -> np.ndarray:
    h, w, _ = frame.shape
    bar_h = max(28, h // 9)
    canvas = np.zeros((h + 2 * bar_h, w, 3), dtype=np.uint8)
    canvas[:, :, :] = 18
    canvas[bar_h : bar_h + h, :, :] = frame

    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", max(11, bar_h // 2 - 1))
    except Exception:
        font = ImageFont.load_default()

    draw.text((8, max(4, (bar_h - 14) // 2)), top_text[:72], fill=(235, 240, 245), font=font)
    bot_color = (90, 235, 130) if success else (235, 210, 120)
    draw.text((8, bar_h + h + max(4, (bar_h - 14) // 2)), bottom_text[:72], fill=bot_color, font=font)
    return np.asarray(img, dtype=np.uint8)


def _make_poster_grid(frames: List[Tuple[str, np.ndarray]], out_path: Path) -> None:
    if not frames:
        return
    sel = frames[:4]
    while len(sel) < 4:
        sel.append(sel[-1])
    h, w, _ = sel[0][1].shape
    grid = np.zeros((2 * h, 2 * w, 3), dtype=np.uint8)
    for idx, (_, fr) in enumerate(sel):
        if fr.shape[:2] != (h, w):
            fr = np.asarray(Image.fromarray(fr).resize((w, h), Image.BILINEAR), dtype=np.uint8)
        r, c = divmod(idx, 2)
        grid[r * h : (r + 1) * h, c * w : (c + 1) * w] = fr
    Image.fromarray(grid).save(out_path)


def run_libero_streaming_closed_loop_demo(
    *,
    model: LingBotVAMegakernel,
    suite_name: str = "libero_10",
    model_slug: str = "lingbot_va",
    model_display: str = "LingBot-VA",
    weights_repo: str = "lerobot/lingbot_va_libero_long",
    backend_stamp: str = "",
    output_demo_dir: str | Path,
    task_ids: Sequence[int] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    episodes_per_task: int = 2,
    max_steps: int = 520,
    record_task_ids: Sequence[int] = (0, 3, 5, 7),
    seed: int = 1000,
    fps: int = 20,
) -> Dict[str, Any]:
    """Run closed-loop streaming MuJoCo evaluation matching ``libero_demo.py`` manifest & video format."""
    os.environ["MUJOCO_GL"] = "egl"
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    out_dir = Path(output_demo_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    suite = benchmark.get_benchmark_dict()[suite_name]()
    results: List[_EpisodeResult] = []
    all_latencies_ms: List[float] = []
    all_e2e_ms: List[float] = []
    all_vae_ms: List[float] = []
    showcase_clips: List[List[np.ndarray]] = []
    poster_frames: List[Tuple[str, np.ndarray]] = []
    record_set = set(int(x) for x in record_task_ids)

    t_wall0 = time.perf_counter()

    for tid in task_ids:
        task = suite.get_task(int(tid))
        bddl_path = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        init_states = suite.get_task_init_states(int(tid))
        instruction = str(task.language)

        env = OffScreenRenderEnv(
            bddl_file_name=bddl_path,
            camera_heights=256,
            camera_widths=256,
        )
        try:
            for ep in range(int(episodes_per_task)):
                model.reset()
                env.seed(int(seed + tid * 100 + ep))
                env.reset()
                obs = env.set_init_state(init_states[ep % len(init_states)])

                dummy_act = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
                for _ in range(10):
                    obs, _, _, _ = env.step(dummy_act)

                should_record = (int(tid) in record_set) and (ep == 0)
                rec_frames: List[np.ndarray] = []
                ep_lats: List[float] = []
                ep_e2e: List[float] = []
                ep_vae: List[float] = []
                success = False
                step = 0
                call_idx = 0

                while step < max_steps:
                    # Standard LeRobot 180-deg upright convention; config.image_hflip=True restores training orientation!
                    agent_rgb = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist_rgb = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    act, chunk_pred = model.select_action(
                        [agent_rgb, wrist_rgb],
                        instruction,
                        seed=int(ep * 1000 + call_idx),
                    )
                    if chunk_pred is not None:
                        ep_lats.append(float(chunk_pred.device_ms))
                        ep_e2e.append(float(chunk_pred.total_ms))
                        ep_vae.append(float(chunk_pred.vae_ms))
                        all_latencies_ms.append(float(chunk_pred.device_ms))
                        all_e2e_ms.append(float(chunk_pred.total_ms))
                        all_vae_ms.append(float(chunk_pred.vae_ms))
                        call_idx += 1

                    obs, reward, done, _ = env.step(np.asarray(act[:7], dtype=np.float64))
                    step += 1

                    if should_record:
                        med_ms = float(np.median(ep_lats)) if ep_lats else 0.0
                        top = f"{model_display} on Blackhole | T{tid} | {med_ms:.0f} ms/16-act"
                        bot = f"{instruction[:48]} | step {step}" + (" | SUCCESS" if (done or reward >= 1.0) else "")
                        # Display upright OpenGL view (vertically flipped raw MuJoCo frame) for clear human viewing!
                        disp_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
                        rec_frames.append(_draw_caption_bar(disp_rgb, top, bot, success=bool(done or reward >= 1.0)))

                    if bool(done) or float(reward) >= 1.0:
                        success = True
                        if should_record and rec_frames:
                            for _ in range(fps // 2):
                                rec_frames.append(rec_frames[-1])
                        break

                vid_rel = None
                poster_fr = None
                if should_record and rec_frames:
                    vid_name = f"{model_slug}_tt_{suite_name}_t{tid}_i{ep}.mp4"
                    vid_path = out_dir / vid_name
                    imageio.mimsave(str(vid_path), rec_frames, fps=fps, codec="libx264", quality=7)
                    vid_rel = vid_name
                    poster_fr = rec_frames[min(len(rec_frames) - 1, len(rec_frames) * 2 // 3)]
                    showcase_clips.append(rec_frames)
                    poster_frames.append((f"T{tid}", poster_fr))

                res = _EpisodeResult(
                    task_id=int(tid),
                    episode_idx=int(ep),
                    task_name=str(task.name),
                    instruction=instruction,
                    success=success,
                    steps=step,
                    n_policy_calls=len(ep_lats),
                    call_latencies_ms=ep_lats,
                    e2e_latencies_ms=ep_e2e,
                    vae_latencies_ms=ep_vae,
                    video_path=vid_rel,
                    poster_frame=poster_fr,
                )
                results.append(res)
                ep_med = float(np.median(ep_lats)) if ep_lats else 0.0
                ep_e2e_med = float(np.median(ep_e2e)) if ep_e2e else 0.0
                ep_vae_med = float(np.median(ep_vae)) if ep_vae else 0.0
                print(
                    f"[{suite_name} | {model_slug}] task={tid:2d} ep={ep} "
                    f"success={int(success)} steps={step:3d} chunks={len(ep_lats):2d} "
                    f"dev_ms={ep_med:.1f} e2e_ms={ep_e2e_med:.1f} vae_ms={ep_vae_med:.1f} | {instruction[:48]}",
                    flush=True,
                )
        finally:
            env.close()

    reel_name = f"{model_slug}_{suite_name}.mp4"
    poster_name = f"{model_slug}_{suite_name}_poster.png"
    if showcase_clips:
        combined: List[np.ndarray] = []
        for clip in showcase_clips:
            combined.extend(clip)
        imageio.mimsave(str(out_dir / reel_name), combined, fps=fps, codec="libx264", quality=7)
        _make_poster_grid(poster_frames, out_dir / poster_name)

    n_total = len(results)
    n_succ = sum(1 for r in results if r.success)
    ci_lo, ci_hi = wilson_ci95(n_succ, n_total)
    steady = all_latencies_ms[2:] if len(all_latencies_ms) > 4 else all_latencies_ms
    arr = np.asarray(steady, dtype=np.float64) if steady else np.array([0.0])
    steady_e2e = all_e2e_ms[2:] if len(all_e2e_ms) > 4 else all_e2e_ms
    arr_e2e = np.asarray(steady_e2e, dtype=np.float64) if steady_e2e else np.array([0.0])
    steady_vae = all_vae_ms[2:] if len(all_vae_ms) > 4 else all_vae_ms
    arr_vae = np.asarray(steady_vae, dtype=np.float64) if steady_vae else np.array([0.0])

    manifest: Dict[str, Any] = {
        "model": model_display,
        "model_slug": model_slug,
        "weights_repo": weights_repo,
        "device": "Tenstorrent Blackhole QuietBox 2 (1 chip, 11x10 scalable grid)",
        "backend": backend_stamp,
        "suite": suite_name,
        "n_tasks": len(task_ids),
        "episodes_per_task": int(episodes_per_task),
        "n_episodes": n_total,
        "n_success": n_succ,
        "success_rate_pct": round(100.0 * n_succ / max(1, n_total), 2),
        "wilson_ci95_pct": [ci_lo, ci_hi],
        "n_action_steps": 16,
        "num_video_steps": int(model.num_video_steps),
        "num_action_steps": int(model.num_action_steps),
        "policy_calls_total": len(all_latencies_ms),
        "infer_ms_median": round(float(np.median(arr)), 2),
        "infer_ms_p10": round(float(np.percentile(arr, 10)), 2),
        "infer_ms_p90": round(float(np.percentile(arr, 90)), 2),
        "infer_ms_mean": round(float(np.mean(arr)), 2),
        "infer_ms_max": round(float(np.max(arr)), 2),
        "amortized_ms_per_action": round(float(np.median(arr)) / 16.0, 2),
        "e2e_ms_median": round(float(np.median(arr_e2e)), 2),
        "e2e_ms_p10": round(float(np.percentile(arr_e2e, 10)), 2),
        "e2e_ms_p90": round(float(np.percentile(arr_e2e, 90)), 2),
        "e2e_ms_mean": round(float(np.mean(arr_e2e)), 2),
        "e2e_ms_max": round(float(np.max(arr_e2e)), 2),
        "amortized_e2e_ms_per_action": round(float(np.median(arr_e2e)) / 16.0, 2),
        "vae_ms_median": round(float(np.median(arr_vae)), 2),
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
                "median_e2e_ms": round(float(np.median(r.e2e_latencies_ms)), 2) if r.e2e_latencies_ms else 0.0,
                "median_vae_ms": round(float(np.median(r.vae_latencies_ms)), 2) if r.vae_latencies_ms else 0.0,
                "video": r.video_path,
            }
            for r in results
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def run_all(
    *,
    weights_repo: str = "lerobot/lingbot_va_libero_long",
    stage_dir: str = "/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/lingbot-va-base-p150",
    hf_repo: str = "changh95/lingbot-va-base-p150",
    suite_name: str = "libero_10",
    episodes_per_task: int = 2,
    demo_video_steps: int = 5,
    demo_action_steps: int = 10,
    push: bool = True,
    mm_fidelity: int = 0,
    att_fidelity: int = 0,
) -> Dict[str, Any]:
    out_root = Path(stage_dir)
    demo_work_dir = Path("/tmp/lingbot_va_demo_work_chip2")
    if demo_work_dir.exists():
        shutil.rmtree(demo_work_dir)
    demo_work_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[lingbot_va] Loading {weights_repo} onto Blackhole Chip 2 "
        f"(mm_fid={mm_fidelity}, att_fid={att_fidelity}, demo steps=({demo_video_steps},{demo_action_steps}))...",
        flush=True,
    )
    model = LingBotVAMegakernel.from_pretrained(
        weights_repo,
        device_id=0,
        dispatch=os.environ.get("PI05_DISPATCH", "tensix"),
        num_video_steps=demo_video_steps,
        num_action_steps=demo_action_steps,
        mm_fidelity=mm_fidelity,
        att_fidelity=att_fidelity,
        load_frozen=True,
        warmup=True,
    )
    try:
        print(f"[lingbot_va] Warmed up! info={json.dumps(model.info(), indent=2)}", flush=True)

        # 1. Measure preset replay latencies across runtime step schedules (zero recompile & zero trace recapture!)
        preset_latencies: List[Tuple[str, float, float, float]] = []
        bench_configs = [
            ("v1_a1_denoise", 1, 1, False),
            ("v4_a8_denoise", 4, 8, False),
            ("v5_a10_denoise", 5, 10, False),
            ("v5_a10_full_chunk", 5, 10, True),
            ("v10_a20_denoise", 10, 20, False),
            ("v10_a20_full_chunk", 10, 20, True),
            ("v20_a50_denoise", 20, 50, False),
            ("v20_a50_full_chunk", 20, 50, True),
        ]
        for pname, vs, as_, inc_kv in bench_configs:
            med, p10, p90 = model.benchmark_replay(
                num_video_steps=vs,
                num_action_steps=as_,
                active_kv=14,
                include_kv_commit=inc_kv,
                n_warmup=2,
                n_iters=10 if vs <= 10 else 6,
            )
            preset_latencies.append((pname, med, p10, p90))
            n_passes = vs + 1 + as_ + (2 if inc_kv else 0)
            print(
                f"[preset] {pname:20s}: median={med:7.2f} ms  p10={p10:7.2f} ms  p90={p90:7.2f} ms  "
                f"({med / n_passes:.2f} ms/pass, {med / 16.0:.2f} ms/act)",
                flush=True,
            )

        # Restore demo runtime step counts
        model.reconfigure_runtime(num_video_steps=demo_video_steps, num_action_steps=demo_action_steps)

        # 2. Full 10-task x 2-episode = 20-episode closed-loop LIBERO-Long (libero_10) MuJoCo demo!
        backend_stamp = (
            f"Blackhole 5-stage persistent ttnn.generic_op megakernel "
            f"(LVA_VAE_ENC + LVA_VIDEO_LOOP + LVA_ACTION_LOOP + LVA_VIDEO_COMMIT + LVA_ACTION_COMMIT, "
            f"5 sealed Metal traces, on-device 3D Wan2.2 VAE + bfp8 30L Wan2.2-5B DiT, grid={model.grid_x}x{model.grid_y}, "
            f"fid={mm_fidelity}/{att_fidelity}, v={demo_video_steps}/a={demo_action_steps}, "
            f"digest={model.kernel_digest})"
        )
        manifest = run_libero_streaming_closed_loop_demo(
            model=model,
            suite_name=suite_name,
            model_slug="lingbot_va",
            model_display="LingBot-VA",
            weights_repo=weights_repo,
            backend_stamp=backend_stamp,
            output_demo_dir=demo_work_dir,
            task_ids=tuple(range(10)),
            episodes_per_task=episodes_per_task,
            max_steps=520 if suite_name == "libero_10" else 280,
            record_task_ids=(0, 3, 5, 7),
            seed=1000,
            fps=20,
        )
        print(
            f"[{suite_name}] DONE: {manifest['n_success']}/{manifest['n_episodes']} "
            f"({manifest['success_rate_pct']}%, CI95={manifest['wilson_ci95_pct']}) "
            f"median={manifest['infer_ms_median']} ms/chunk ({manifest['amortized_ms_per_action']} ms/action, "
            f"p10={manifest['infer_ms_p10']}, p90={manifest['infer_ms_p90']})",
            flush=True,
        )

        # 3. Assemble package via build_and_upload_hf_package (push=False first so we accurately stamp suite & paper URL)
        lva_pkg_dir = Path(__file__).resolve().parent
        common_py = lva_pkg_dir.parent / "common.py"
        spec = HFPackageSpec(
            hf_repo=hf_repo,
            model_name="lingbot-va-base-p150",
            model_display="LingBot-VA",
            model_family_tag="wam",
            base_weights_repo="lerobot/lingbot_va_base",
            demo_weights_repo=weights_repo,
            license_name="apache-2.0",
            paper_arxiv="0000.00000",  # replaced cleanly with official Robbyant/lingbot-va link below
            stages_summary=[
                (
                    "Stage 0 (`LVA_VAE_ENC`)",
                    "On-device streaming 3D Causal Wan2.2 VAE Encoder (`F in {1, 12, 16}` frames x 2 cameras 128x128, Row-Aligned TILE_LAYOUT + Associative FPU Shift + 8-bank bfp8 multicast + persistent causal feature cache; `35.3 ms` device / `39.2 ms` E2E for `F=16` vs `1,307 ms` Host CPU, `33.8x` faster, PCC `0.9999`) captured in its own sealed Metal trace.",
                ),
                (
                    "Stage 1 (`LVA_VIDEO_LOOP`)",
                    "30L Wan2.2-5B Video DiT (`H=3072`, `F=14336`, `24` heads x `128`, `MT=8` batched `B=2` CFG = `256` tokens in ONE 4.50 GB bfp8 8-bank weight stream, permanent L1 fp32 residual `CB_XRES`, 16x-compact transposed stat tree, 3-slot 2-Hub Dual-NoC bfp8 K-block multicast, exact `[even|odd]` 3D complex RoPE, 4-row KV multicast bfp8 streaming FlashAttention up to 80 tiles, exact pad-collapsed 64-slot text cross-attention, Horner GELU-tanh, on-device CFG + FlowMatch Euler loop + clean `t=0` pred-KV pass) in ONE persistent `ttnn.generic_op` Metal trace.",
                ),
                (
                    "Stage 2 (`LVA_ACTION_LOOP`)",
                    "30L Wan2.2-5B Action DiT (`MT=1`, `B=1`, `16` action tokens = 4 frames x 4 actions/frame) sharing the EXACT same 4.50 GB bfp8 weight arena & bfp8 streaming KV cache, 4-way split-K Action SDPA, running runtime `N` FlowMatch denoising steps (`1..50`) with `is_first_chunk` conditioning & action channel masking in ONE persistent `ttnn.generic_op` Metal trace.",
                ),
                (
                    "Stages 3 & 4 (`LVA_VIDEO_COMMIT` + `LVA_ACTION_COMMIT`)",
                    "1-pass `B=2` CFG real-keyframe video & executed-action KV-cache commit stages (`update_cache=2`, skipping final `proj_out`) into the 5-tile interleaved 15-chunk FIFO ring cache (`attn_window=30`), captured in sealed Metal traces.",
                ),
            ],
            compiled_params=[
                ("worker_grid", "TT_MK_DISPATCH / PI05_DISPATCH", "`11x10` (tensix scalable) or `12x10` (eth)", "11x10"),
                ("num_cameras", "num_cameras", "2 (width-concat 128x128 -> 8x16 latent)", "2"),
                ("frame_chunk_size / action_per_frame", "compiled geometry", "4 frames x 4 actions/frame = 16 actions/chunk", "4 / 4"),
                ("max_kv_tiles / txt_kv_slots", "compiled KV ring & collapsed text KV", "80 KV tiles (`attn_window=30`) / 64 text slots", "80 / 64"),
                ("mm_fidelity", "LVA_MM_FID", "LoFi (0) / HiFi2 (2) / HiFi3 (3)", str(mm_fidelity)),
                ("att_fidelity", "LVA_ATT_FID", "LoFi (0) / HiFi2 (2) / HiFi3 (3)", str(att_fidelity)),
            ],
            runtime_params=[
                ("num_video_steps", "CTRL_BUF + MOD_TAB_VID (zero recompile/recapture!)", "1..25", str(demo_video_steps)),
                ("num_action_steps", "CTRL_BUF + MOD_TAB_ACT (zero recompile/recapture!)", "1..50", str(demo_action_steps)),
                ("guidance_scale", "CTRL_BUF (video CFG scale)", "1.0..10.0", "5.0"),
                ("snr_shift / action_snr_shift", "FlowMatch scheduler shifts", "> 0.0", "5.0 / 0.05"),
                ("active_kv_tiles / kv_write_slot", "CTRL_BUF (dynamic per-chunk KV ring)", "1..80 / 0..79", "auto"),
                ("images", "2 RGB camera frames (agentview, wrist)", "256x256 -> 128x128 (`image_hflip=True`)", "required"),
                ("prompt / instruction", "cached UMT5-XXL + pad-collapsed 30L text KV", "natural language", "required"),
                ("seed", "FlowMatch noise seed", "int", "0"),
            ],
            preset_latencies=preset_latencies,
            kernel_digest=model.kernel_digest,
            demo_manifest=manifest,
            code_sources=[
                (lva_pkg_dir / "kernels", "tt_lerobot/megakernel/lingbot_va/kernels"),
                (lva_pkg_dir / "__init__.py", "tt_lerobot/megakernel/lingbot_va/__init__.py"),
                (lva_pkg_dir / "config.py", "tt_lerobot/megakernel/lingbot_va/config.py"),
                (lva_pkg_dir / "weights.py", "tt_lerobot/megakernel/lingbot_va/weights.py"),
                (lva_pkg_dir / "vae_program.py", "tt_lerobot/megakernel/lingbot_va/vae_program.py"),
                (lva_pkg_dir / "dit_program.py", "tt_lerobot/megakernel/lingbot_va/dit_program.py"),
                (lva_pkg_dir / "model.py", "tt_lerobot/megakernel/lingbot_va/model.py"),
                (lva_pkg_dir / "eval_libero_and_publish.py", "tt_lerobot/megakernel/lingbot_va/eval_libero_and_publish.py"),
                (lva_pkg_dir / "server.py", "server/app.py"),
                (lva_pkg_dir.parent / "__init__.py", "tt_lerobot/megakernel/__init__.py"),
                (common_py, "tt_lerobot/megakernel/common.py"),
            ],
            demo_dir=demo_work_dir,
            extra_tags=("lingbot-va", "wan2.2", "world-model", "video-action", "lerobot", "libero", "flow-matching"),
        )
        pkg_root = build_and_upload_hf_package(spec, stage_dir=out_root, push=False)

        # Accurately label suite (LIBERO-Long / libero_10) & official upstream link in README.md and demo/README.md!
        suite_title = "LIBERO-Long (`libero_10`)" if suite_name == "libero_10" else "LIBERO-Spatial (`libero_spatial`)"
        for md_rel in ("README.md", "demo/README.md"):
            p = pkg_root / md_rel
            txt = p.read_text()
            txt = txt.replace("LIBERO-Spatial Closed-Loop Demo", f"{suite_title} Closed-Loop Demo")
            txt = txt.replace("MuJoCo `libero_spatial`", f"MuJoCo `{suite_name}` (LIBERO-Long)")
            txt = txt.replace(
                "[arXiv:0000.00000](https://arxiv.org/abs/0000.00000)",
                "[Robbyant/lingbot-va](https://github.com/Robbyant/lingbot-va)",
            )
            txt = txt.replace(
                f"median **{manifest['infer_ms_median']:.2f} ms**",
                f"median **{manifest['infer_ms_median']:.2f} ms / 16-action chunk** (**{manifest['amortized_ms_per_action']:.2f} ms / action**, `v={demo_video_steps}, a={demo_action_steps}`)",
            )
            p.write_text(txt)

        summary = {
            "hf_repo": f"https://huggingface.co/{hf_repo}",
            "kernel_digest": model.kernel_digest,
            "preset_latencies": [
                {"preset": n, "median_ms": m, "p10_ms": p10, "p90_ms": p90}
                for n, m, p10, p90 in preset_latencies
            ],
            "demo_manifest": {k: v for k, v in manifest.items() if k != "episodes"},
            "package_dir": str(pkg_root),
            "pushed": push,
        }
        (pkg_root / "summary.json").write_text(json.dumps(summary, indent=2))

        if push:
            from huggingface_hub import HfApi

            api = HfApi()
            api.create_repo(repo_id=hf_repo, repo_type="model", exist_ok=True)
            api.upload_folder(
                folder_path=str(pkg_root),
                repo_id=hf_repo,
                repo_type="model",
                commit_message=(
                    f"Publish lingbot-va-base-p150 modular persistent Blackhole megakernel + "
                    f"{suite_name} closed-loop demo ({manifest['n_success']}/{manifest['n_episodes']}, "
                    f"{manifest['infer_ms_median']} ms/16-act)"
                ),
            )
            print(f"[hf_package] Published https://huggingface.co/{hf_repo}", flush=True)

        return summary
    finally:
        model.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="lerobot/lingbot_va_libero_long")
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--episodes-per-task", type=int, default=2)
    parser.add_argument("--video-steps", type=int, default=5)
    parser.add_argument("--action-steps", type=int, default=10)
    parser.add_argument("--no-push", action="store_true")
    parser.add_argument("--mm-fid", type=int, default=0)
    parser.add_argument("--att-fid", type=int, default=0)
    args = parser.parse_args()
    summary = run_all(
        weights_repo=args.weights,
        suite_name=args.suite,
        episodes_per_task=args.episodes_per_task,
        demo_video_steps=args.video_steps,
        demo_action_steps=args.action_steps,
        push=not args.no_push,
        mm_fidelity=args.mm_fid,
        att_fidelity=args.att_fid,
    )
    print("\n=== FINAL SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
