"""Closed-loop LIBERO MuJoCo Demo & Benchmark Harness (high-res 640x552 + Wrist PiP + smooth settle).

Evaluates any Blackhole modular megakernel policy closed-loop in MuJoCo ``libero_spatial`` (or ``libero_10``),
recording:
  - Per-episode success/failure, steps, and **per-call Blackhole device latency** (median, p10, p90, mean)
  - Crisp 640x552 H.264 (yuv420p, +faststart) per-task ``.mp4`` clips with Agentview + Wrist PiP,
    non-clipping auto-fitted captions, live latency/Hz telemetry, and 0.8s post-success follow-through settle
  - Combined showcase ``.mp4`` reel + 2x2 final-settled poster PNG
  - ``demo/manifest.json`` ready for Hugging Face upload
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .common import wilson_ci95

FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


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


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = FONT_BOLD_PATH if bold else FONT_REG_PATH
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def _fit_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    sizes: Sequence[int] = (14, 13, 12, 11, 10),
    bold: bool = True,
) -> Tuple[str, ImageFont.FreeTypeFont | ImageFont.ImageFont]:
    """Select the largest font size that fits ``text`` inside ``max_width`` px; ellipsis only as last resort."""
    for sz in sizes:
        f = _load_font(sz, bold=bold)
        if draw.textlength(text, font=f) <= max_width:
            return text, f
    f = _load_font(sizes[-1], bold=bold)
    ell = "..."
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if draw.textlength(text[:mid] + ell, font=f) <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return (text[:lo].rstrip() + ell) if lo > 0 else text[:1], f


def encode_h264_mp4(frames: Sequence[np.ndarray], out_path: str | Path, fps: int = 20) -> None:
    """Encode RGB uint8 frames as browser-ready H.264 yuv420p MP4 (+faststart)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        return
    h, w, _ = frames[0].shape
    # Ensure even dimensions for yuv420p
    w_even = w - (w % 2)
    h_even = h - (h % 2)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{w_even}x{h_even}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20",
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
            str(out),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for fr in frames:
            if fr.shape[0] != h_even or fr.shape[1] != w_even:
                fr = fr[:h_even, :w_even]
            proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        rc = proc.wait()
        if rc == 0:
            return
        raise RuntimeError(f"ffmpeg failed (rc={rc}): {err[-400:]}")
    imageio.mimsave(str(out), list(frames), fps=fps, codec="libx264", quality=7)


def render_libero_frame(
    agent_rgb: np.ndarray,
    wrist_rgb: Optional[np.ndarray],
    *,
    model_display: str,
    suite_label: str,
    task_id: int,
    instruction: str,
    step: int,
    max_steps: int,
    median_ms: float,
    success: bool = False,
    hardware_label: str = "Blackhole 11x10",
) -> np.ndarray:
    """Render a crisp 640x552 showcase frame with 480x480 Agentview, 160x160 Wrist PiP, telemetry, and auto-fitted bars."""
    W, H_TOP, H_MAIN, H_BOT = 640, 36, 480, 36
    H = H_TOP + H_MAIN + H_BOT  # 552
    LEFT_W = 480
    SIDE_W = W - LEFT_W  # 160

    canvas = Image.new("RGB", (W, H), (13, 17, 23))
    draw = ImageDraw.Draw(canvas)

    # 1. Main Agentview (480x480)
    agent_img = Image.fromarray(agent_rgb).resize((LEFT_W, H_MAIN), Image.Resampling.LANCZOS)
    canvas.paste(agent_img, (0, H_TOP))

    # Subtle AGENTVIEW label pill
    f_tag = _load_font(10, bold=True)
    draw.rounded_rectangle([8, H_TOP + 8, 86, H_TOP + 25], radius=4, fill=(13, 17, 23))
    draw.text((14, H_TOP + 11), "AGENTVIEW", fill=(210, 220, 235), font=f_tag)

    # 2. Right Sidebar (160x480)
    draw.rectangle([LEFT_W, H_TOP, W, H_TOP + H_MAIN], fill=(18, 22, 30))
    draw.line([(LEFT_W, H_TOP), (LEFT_W, H_TOP + H_MAIN)], fill=(42, 50, 64), width=1)

    if wrist_rgb is not None:
        wrist_img = Image.fromarray(wrist_rgb).resize((SIDE_W, SIDE_W), Image.Resampling.LANCZOS)
        canvas.paste(wrist_img, (LEFT_W, H_TOP))
        draw.rounded_rectangle([LEFT_W + 6, H_TOP + 6, LEFT_W + 84, H_TOP + 23], radius=4, fill=(13, 17, 23))
        draw.text((LEFT_W + 12, H_TOP + 9), "WRIST CAM", fill=(210, 220, 235), font=f_tag)
        y_cur = H_TOP + SIDE_W + 14
    else:
        y_cur = H_TOP + 18

    # Telemetry rows inside sidebar
    f_lbl = _load_font(10, bold=True)
    f_val = _load_font(13, bold=True)
    f_big = _load_font(17, bold=True)
    sx = LEFT_W + 12

    draw.text((sx, y_cur), "ACCELERATOR", fill=(130, 145, 168), font=f_lbl)
    hw_txt, f_hw = _fit_text(draw, hardware_label, SIDE_W - 22, sizes=(12, 11, 10), bold=True)
    draw.text((sx, y_cur + 14), hw_txt, fill=(230, 238, 248), font=f_hw)
    y_cur += 44

    draw.text((sx, y_cur), "BENCHMARK", fill=(130, 145, 168), font=f_lbl)
    bm_txt, f_bm = _fit_text(draw, f"{suite_label} · T{task_id}", SIDE_W - 22, sizes=(12, 11, 10), bold=True)
    draw.text((sx, y_cur + 14), bm_txt, fill=(230, 238, 248), font=f_bm)
    y_cur += 44

    draw.text((sx, y_cur), "DEVICE LATENCY", fill=(130, 145, 168), font=f_lbl)
    lat_str = f"{median_ms:.1f} ms" if median_ms > 0 else "—"
    hz_str = f"{1000.0 / median_ms:.1f} Hz" if median_ms > 0 else ""
    draw.text((sx, y_cur + 14), lat_str, fill=(86, 212, 255), font=f_big)
    if hz_str:
        draw.text((sx, y_cur + 35), hz_str, fill=(140, 195, 225), font=f_val)
    y_cur += 62

    draw.text((sx, y_cur), "ROLLOUT PROGRESS", fill=(130, 145, 168), font=f_lbl)
    draw.text((sx, y_cur + 14), f"Step {step} / {max_steps}", fill=(225, 232, 240), font=f_val)
    bar_x0, bar_x1, bar_y0, bar_y1 = sx, W - 12, y_cur + 34, y_cur + 42
    draw.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y1], radius=3, fill=(36, 44, 58))
    frac = min(1.0, max(0.0, float(step) / max(1, int(max_steps))))
    fill_w = max(4, int((bar_x1 - bar_x0) * (1.0 if success else frac)))
    bar_col = (52, 211, 130) if success else (86, 180, 255)
    draw.rounded_rectangle([bar_x0, bar_y0, bar_x0 + fill_w, bar_y1], radius=3, fill=bar_col)
    y_cur += 60

    # Status Pill
    pill_y0 = min(y_cur + 6, H_TOP + H_MAIN - 42)
    pill_y1 = pill_y0 + 30
    if success:
        draw.rounded_rectangle([sx, pill_y0, W - 12, pill_y1], radius=6, fill=(22, 130, 74))
        st_txt = "SUCCESS"
        st_col = (240, 255, 246)
    else:
        draw.rounded_rectangle([sx, pill_y0, W - 12, pill_y1], radius=6, fill=(44, 52, 68))
        st_txt = "RUNNING"
        st_col = (225, 205, 130)
    f_st = _load_font(13, bold=True)
    tw = draw.textlength(st_txt, font=f_st)
    draw.text((sx + ((W - 12 - sx) - tw) / 2, pill_y0 + 7), st_txt, fill=st_col, font=f_st)

    # 3. Top Header Bar (640x36) — NEVER clips!
    draw.rectangle([0, 0, W, H_TOP], fill=(13, 17, 23))
    draw.line([(0, H_TOP - 1), (W, H_TOP - 1)], fill=(38, 46, 60), width=1)

    right_edge = W - 10
    if success:
        badge_w = 50
        draw.rounded_rectangle([right_edge - badge_w, 7, right_edge, H_TOP - 7], radius=5, fill=(22, 138, 78))
        f_b = _load_font(11, bold=True)
        bw = draw.textlength("PASS", font=f_b)
        draw.text((right_edge - badge_w + (badge_w - bw) / 2, 11), "PASS", fill=(245, 255, 248), font=f_b)
        right_edge -= badge_w + 10

    ms_badge = f"{median_ms:.1f} ms/call" if median_ms > 0 else ""
    f_ms = _load_font(12, bold=True)
    if ms_badge:
        mw = draw.textlength(ms_badge, font=f_ms)
        draw.text((right_edge - mw, 10), ms_badge, fill=(86, 212, 255), font=f_ms)
        right_edge -= int(mw) + 14

    top_title = f"{model_display} · {hardware_label} | {suite_label} T{task_id}"
    top_fit, f_top = _fit_text(draw, top_title, max(120, right_edge - 12), sizes=(14, 13, 12, 11), bold=True)
    draw.text((12, 10), top_fit, fill=(238, 242, 248), font=f_top)

    # 4. Bottom Instruction Bar (640x36) — full instruction auto-fitted, NEVER clips!
    y_bot = H_TOP + H_MAIN
    draw.rectangle([0, y_bot, W, H], fill=(13, 17, 23))
    draw.line([(0, y_bot), (W, y_bot)], fill=(38, 46, 60), width=1)

    step_str = f"step {step}"
    f_step = _load_font(12, bold=True)
    sw = draw.textlength(step_str, font=f_step)
    draw.text((W - 12 - sw, y_bot + 10), step_str, fill=(160, 175, 195), font=f_step)

    max_inst_w = W - 28 - int(sw)
    inst_fit, f_inst = _fit_text(draw, f'"{instruction}"', max_inst_w, sizes=(13, 12, 11, 10, 9), bold=False)
    inst_col = (110, 240, 165) if success else (240, 220, 150)
    draw.text((12, y_bot + 11), inst_fit, fill=inst_col, font=f_inst)

    return np.asarray(canvas, dtype=np.uint8)


def _draw_caption_bar(frame: np.ndarray, top_text: str, bottom_text: str, success: bool = False) -> np.ndarray:
    """Backwards-compatible caption bar that upscales narrow frames to >= 512px and auto-fits text cleanly."""
    h, w, _ = frame.shape
    if w < 512:
        scale = 512 / float(w)
        new_w, new_h = 512, int(round(h * scale))
        new_h -= new_h % 2
        frame = np.asarray(Image.fromarray(frame).resize((new_w, new_h), Image.Resampling.LANCZOS), dtype=np.uint8)
        h, w, _ = frame.shape
    bar_h = 34
    canvas = Image.new("RGB", (w, h + 2 * bar_h), (15, 19, 26))
    canvas.paste(Image.fromarray(frame), (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    top_fit, f_top = _fit_text(draw, top_text, w - 20, sizes=(13, 12, 11, 10), bold=True)
    bot_fit, f_bot = _fit_text(draw, bottom_text, w - 20, sizes=(12, 11, 10, 9), bold=False)
    draw.text((10, 9), top_fit, fill=(235, 240, 245), font=f_top)
    bot_color = (90, 235, 130) if success else (235, 210, 120)
    draw.text((10, bar_h + h + 9), bot_fit, fill=bot_color, font=f_bot)
    return np.asarray(canvas, dtype=np.uint8)


def _make_poster_grid(frames: List[Tuple[str, np.ndarray]], out_path: Path) -> None:
    """Create a crisp 2x2 poster PNG from up to 4 showcase frames with thin dark divider lines."""
    if not frames:
        return
    sel = frames[:4]
    while len(sel) < 4:
        sel.append(sel[-1])
    h, w, _ = sel[0][1].shape
    pad = 4
    grid = np.full((2 * h + pad, 2 * w + pad, 3), 10, dtype=np.uint8)
    for idx, (_, fr) in enumerate(sel):
        if fr.shape[:2] != (h, w):
            fr = np.asarray(Image.fromarray(fr).resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)
        r, c = divmod(idx, 2)
        y0 = r * (h + pad)
        x0 = c * (w + pad)
        grid[y0 : y0 + h, x0 : x0 + w] = fr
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
    suite_name: str = "libero_spatial",
    hardware_label: str = "Blackhole 11x10",
    follow_through_steps: int = 16,
    hold_final_frames: int = 12,
) -> Dict[str, Any]:
    """Run closed-loop LIBERO MuJoCo evaluation + record 640x552 demo videos & manifest.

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

    suite = benchmark.get_benchmark_dict()[suite_name]()
    suite_label = "LIBERO-Spatial" if suite_name == "libero_spatial" else ("LIBERO-10" if suite_name == "libero_10" else suite_name)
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

                    # Record initial step-0 frame cleanly once we have latency
                    if should_record and step == 0:
                        med_ms0 = float(np.median(ep_lats)) if ep_lats else 0.0
                        rec_frames.append(
                            render_libero_frame(
                                agent_rgb,
                                wrist_rgb,
                                model_display=model_display,
                                suite_label=suite_label,
                                task_id=int(tid),
                                instruction=instruction,
                                step=0,
                                max_steps=max_steps,
                                median_ms=med_ms0,
                                success=False,
                                hardware_label=hardware_label,
                            )
                        )

                    act = action_queue.pop(0)
                    obs, reward, done, _ = env.step(act)
                    step += 1
                    is_succ = bool(done) or float(reward) >= 1.0

                    if should_record:
                        post_agent = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                        post_wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                        med_ms = float(np.median(ep_lats)) if ep_lats else 0.0
                        rec_frames.append(
                            render_libero_frame(
                                post_agent,
                                post_wrist,
                                model_display=model_display,
                                suite_label=suite_label,
                                task_id=int(tid),
                                instruction=instruction,
                                step=step,
                                max_steps=max_steps,
                                median_ms=med_ms,
                                success=is_succ,
                                hardware_label=hardware_label,
                            )
                        )

                    if is_succ:
                        success = True
                        if should_record:
                            # Smooth post-success follow-through so gripper opens & lifts slightly and object settles visibly
                            med_ms = float(np.median(ep_lats)) if ep_lats else 0.0
                            for ft in range(int(follow_through_steps)):
                                ft_act = np.array(
                                    [0.0, 0.0, 0.12 if ft < 6 else 0.0, 0.0, 0.0, 0.0, -1.0],
                                    dtype=np.float64,
                                )
                                obs, _, _, _ = env.step(ft_act)
                                post_agent = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                                post_wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                                rec_frames.append(
                                    render_libero_frame(
                                        post_agent,
                                        post_wrist,
                                        model_display=model_display,
                                        suite_label=suite_label,
                                        task_id=int(tid),
                                        instruction=instruction,
                                        step=step,
                                        max_steps=max_steps,
                                        median_ms=med_ms,
                                        success=True,
                                        hardware_label=hardware_label,
                                    )
                                )
                            for _ in range(int(hold_final_frames)):
                                rec_frames.append(rec_frames[-1])
                        break

                vid_rel = None
                poster_fr = None
                if should_record and rec_frames:
                    vid_name = f"{model_slug}_tt_{suite_name}_t{tid}_i{ep}.mp4"
                    vid_path = out_dir / vid_name
                    encode_h264_mp4(rec_frames, vid_path, fps=fps)
                    vid_rel = vid_name
                    # Use the final settled SUCCESS frame for the 2x2 poster!
                    poster_fr = rec_frames[-1]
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
                    f"[{suite_name} | {model_slug}] task={tid:2d} ep={ep} "
                    f"success={int(success)} steps={step:3d} calls={len(ep_lats):2d} "
                    f"median_ms={ep_med:.1f} | {instruction[:48]}",
                    flush=True,
                )
        finally:
            env.close()

    # Build combined showcase MP4 + 2x2 poster PNG
    reel_name = f"{model_slug}_{suite_name}.mp4"
    poster_name = f"{model_slug}_{suite_name}_poster.png"
    if showcase_clips:
        combined: List[np.ndarray] = []
        for clip in showcase_clips:
            combined.extend(clip)
        encode_h264_mp4(combined, out_dir / reel_name, fps=fps)
        _make_poster_grid(poster_frames, out_dir / poster_name)

    n_total = len(results)
    n_succ = sum(1 for r in results if r.success)
    ci_lo, ci_hi = wilson_ci95(n_succ, n_total)
    steady = all_latencies_ms[2:] if len(all_latencies_ms) > 4 else all_latencies_ms
    arr = np.asarray(steady, dtype=np.float64) if steady else np.array([0.0])

    manifest: Dict[str, Any] = {
        "model": model_display,
        "model_slug": model_slug,
        "weights_repo": weights_repo,
        "device": f"Tenstorrent Blackhole QuietBox 2 ({hardware_label})",
        "backend": backend_stamp,
        "suite": suite_name,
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
