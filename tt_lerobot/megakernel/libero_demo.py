"""Closed-loop LIBERO-Spatial MuJoCo Demo & Benchmark Harness (matches ``changh95/pi05-base-p150/demo/``).

Evaluates any Blackhole modular megakernel policy closed-loop in MuJoCo ``libero_spatial``,
recording:
  - Per-episode success/failure, steps, and **per-call Blackhole device latency** (median, p10, p90, mean)
  - Captioned per-task ``.mp4`` clips (``<model>_tt_libero_spatial_t{tid}_i{ep}.mp4``)
  - Combined showcase ``.mp4`` reel (``<model>_libero_spatial.mp4``) + 4-panel poster PNG
  - ``demo/manifest.json`` + ``demo/README.md`` ready for Hugging Face upload
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .common import wilson_ci95


@dataclass
class EpisodeDemoResult:
    task_id: int
    episode_idx: int
    task_name: str
    instruction: str
    success: bool
    steps: int
    n_policy_calls: int
    call_latencies_ms: List[float]
    video_path: Optional[str] = None
    poster_frame: Optional[np.ndarray] = None


def _draw_caption_bar(frame: np.ndarray, top_text: str, bottom_text: str, success: bool = False) -> np.ndarray:
    """Render a crisp dark caption bar at top and bottom of an RGB uint8 frame."""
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
    """Create a 2x2 poster PNG from up to 4 showcase frames."""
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


def run_libero_spatial_closed_loop_demo(
    *,
    model_slug: str,
    model_display: str,
    weights_repo: str,
    backend_stamp: str,
    predict_chunk_fn: Callable[[Dict[str, Any]], Tuple[np.ndarray, float]],
    output_demo_dir: str | Path,
    task_ids: Sequence[int] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    episodes_per_task: int = 2,
    n_action_steps: int = 10,
    max_steps: int = 220,
    record_task_ids: Sequence[int] = (0, 3, 5, 7),
    seed: int = 1000,
    fps: int = 20,
    reset_fn: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Run closed-loop LIBERO-Spatial MuJoCo evaluation + record demo videos & manifest.

    ``predict_chunk_fn(obs_dict)`` receives:
      - ``agentview_rgb``: ``[H, W, 3]`` uint8 upright RGB (already 180-deg rotated for MuJoCo -> LeRobot)
      - ``wrist_rgb``: ``[H, W, 3]`` uint8 upright RGB
      - ``state``: ``[8]`` float32 ``[eef_pos(3), axis_angle(3), gripper_qpos(2)]``
      - ``instruction``: ``str`` language task
      - ``raw_obs``: raw MuJoCo obs dict
    and returns ``(action_chunk [T, 7] float32, device_latency_ms float)``.
    """
    os.environ["MUJOCO_GL"] = "egl"
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle

    out_dir = Path(output_demo_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    results: List[EpisodeDemoResult] = []
    all_latencies_ms: List[float] = []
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
                if reset_fn is not None:
                    reset_fn()
                env.seed(int(seed + tid * 100 + ep))
                env.reset()
                obs = env.set_init_state(init_states[ep % len(init_states)])

                # Standard LIBERO settle steps (wait 10 dummy no-op frames for objects to rest)
                dummy_act = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
                for _ in range(10):
                    obs, _, _, _ = env.step(dummy_act)

                should_record = (int(tid) in record_set) and (ep == 0)
                rec_frames: List[np.ndarray] = []
                ep_lats: List[float] = []
                action_queue: List[np.ndarray] = []
                success = False
                step = 0

                while step < max_steps:
                    # MuJoCo offscreen camera is vertically flipped (180 deg) relative to LeRobot upright convention
                    agent_rgb = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist_rgb = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
                    eef_aa = np.asarray(quat2axisangle(obs["robot0_eef_quat"]), dtype=np.float32)
                    grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)
                    state = np.concatenate([eef_pos, eef_aa, grip], axis=0).astype(np.float32)

                    if not action_queue:
                        chunk, lat_ms = predict_chunk_fn(
                            {
                                "agentview_rgb": agent_rgb,
                                "wrist_rgb": wrist_rgb,
                                "state": state,
                                "instruction": instruction,
                                "raw_obs": obs,
                            }
                        )
                        ep_lats.append(float(lat_ms))
                        all_latencies_ms.append(float(lat_ms))
                        n_take = min(int(n_action_steps), int(chunk.shape[0]))
                        for k in range(n_take):
                            action_queue.append(np.asarray(chunk[k, :7], dtype=np.float64))

                    act = action_queue.pop(0)
                    obs, reward, done, _ = env.step(act)
                    step += 1

                    if should_record:
                        med_ms = float(np.median(ep_lats)) if ep_lats else 0.0
                        top = f"{model_display} on Blackhole | T{tid} | {med_ms:.1f} ms/call"
                        bot = f"{instruction[:48]} | step {step}" + (" | SUCCESS" if (done or reward >= 1.0) else "")
                        rec_frames.append(_draw_caption_bar(agent_rgb, top, bot, success=bool(done or reward >= 1.0)))

                    if bool(done) or float(reward) >= 1.0:
                        success = True
                        if should_record and rec_frames:
                            # Hold final success frame briefly (0.5 s)
                            for _ in range(fps // 2):
                                rec_frames.append(rec_frames[-1])
                        break

                vid_rel = None
                poster_fr = None
                if should_record and rec_frames:
                    vid_name = f"{model_slug}_tt_libero_spatial_t{tid}_i{ep}.mp4"
                    vid_path = out_dir / vid_name
                    imageio.mimsave(str(vid_path), rec_frames, fps=fps, codec="libx264", quality=7)
                    vid_rel = vid_name
                    poster_fr = rec_frames[min(len(rec_frames) - 1, len(rec_frames) * 2 // 3)]
                    showcase_clips.append(rec_frames)
                    poster_frames.append((f"T{tid}", poster_fr))

                res = EpisodeDemoResult(
                    task_id=int(tid),
                    episode_idx=int(ep),
                    task_name=str(task.name),
                    instruction=instruction,
                    success=success,
                    steps=step,
                    n_policy_calls=len(ep_lats),
                    call_latencies_ms=ep_lats,
                    video_path=vid_rel,
                    poster_frame=poster_fr,
                )
                results.append(res)
                ep_med = float(np.median(ep_lats)) if ep_lats else 0.0
                print(
                    f"[libero_spatial | {model_slug}] task={tid:2d} ep={ep} "
                    f"success={int(success)} steps={step:3d} calls={len(ep_lats):2d} "
                    f"median_ms={ep_med:.1f} | {instruction[:48]}",
                    flush=True,
                )
        finally:
            env.close()

    # Build combined showcase MP4 + 2x2 poster PNG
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
    # Exclude first 2 warmup calls from steady-state latency stats if available
    steady = all_latencies_ms[2:] if len(all_latencies_ms) > 4 else all_latencies_ms
    arr = np.asarray(steady, dtype=np.float64) if steady else np.array([0.0])

    manifest: Dict[str, Any] = {
        "model": model_display,
        "model_slug": model_slug,
        "weights_repo": weights_repo,
        "device": "Tenstorrent Blackhole QuietBox 2 (1 chip, 11x10 scalable grid)",
        "backend": backend_stamp,
        "suite": "libero_spatial",
        "n_tasks": len(task_ids),
        "episodes_per_task": int(episodes_per_task),
        "n_episodes": n_total,
        "n_success": n_succ,
        "success_rate_pct": round(100.0 * n_succ / max(1, n_total), 2),
        "wilson_ci95_pct": [ci_lo, ci_hi],
        "n_action_steps": int(n_action_steps),
        "policy_calls_total": len(all_latencies_ms),
        "infer_ms_median": round(float(np.median(arr)), 2),
        "infer_ms_p10": round(float(np.percentile(arr, 10)), 2),
        "infer_ms_p90": round(float(np.percentile(arr, 90)), 2),
        "infer_ms_mean": round(float(np.mean(arr)), 2),
        "infer_ms_max": round(float(np.max(arr)), 2),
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
