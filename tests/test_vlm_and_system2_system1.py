"""Priority 3 End-to-End Tests: Blackhole Qwen3-VL-4B OpenAI Server, Unmodified
``lerobot-annotate``, Unmodified ``VlmPlanner``, and Simultaneous Dual-Chip
System 2 (Chip 2 VLM) + System 1 (Chip 0 PolicyServer) on QuietBox 2.

Run on QuietBox 2 (launches isolated Chip 2 & Chip 0 subprocesses via ``scripts/tt_env.sh``):
  source .venv/bin/activate
  pytest tests/test_vlm_and_system2_system1.py -v -s
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.inference import (
    ExecutionMode,
    PolicyQuery,
    QueryKind,
    RemoteInferenceConfig,
    dispatch_tick,
)
from lerobot.remote_inference import RemoteClient, RemoteInferenceEngine
from lerobot.rollout.planner import PlannerConfig, VlmPlanner
from lerobot.utils.action_interpolator import ActionInterpolator

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOLVLA_CKPT = REPO_ROOT / "outputs/smolvla_so101_4chip_lora/pretrained_model"
SO101_JOINTS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_http(url: str, proc: subprocess.Popen, timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"Server exited early rc={proc.returncode}:\n{out[-4000:]}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Timed out waiting for {url}")


def _stop_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
    except Exception:
        proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        proc.wait(timeout=5)


def _tensor_to_hwc_uint8(t: Any) -> np.ndarray:
    arr = t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
    if arr.ndim == 3 and arr.shape[0] in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return arr


@pytest.fixture(scope="module")
def vlm_server_chip2():
    """Start Blackhole ``tt-lerobot-vlm-server`` on Chip 2 for all Priority 3 tests."""
    port = _free_tcp_port()
    log_path = REPO_ROOT / ".run" / "test_vlm_chip2.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w")

    cmd = (
        f"source {REPO_ROOT}/scripts/tt_env.sh 1chip 2 && "
        f"source {REPO_ROOT}/.venv/bin/activate && "
        f"exec tt-lerobot-vlm-server --model Qwen/Qwen3-VL-4B-Instruct "
        f"--host 127.0.0.1 --port {port} --max_seq_len 8192"
    )
    proc = subprocess.Popen(
        ["bash", "-lc", cmd],
        cwd=str(REPO_ROOT),
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    api_base = f"http://127.0.0.1:{port}/v1"
    try:
        _wait_for_http(f"{api_base}/models", proc, timeout_s=180.0)
        yield api_base
    finally:
        _stop_proc(proc)
        log_file.close()


@pytest.fixture(scope="module")
def so101_real_frames():
    """Load real SO-101 frames from episode 0 of ``lerobot/svla_so101_pickplace``."""
    ds = LeRobotDataset("lerobot/svla_so101_pickplace", episodes=[0])
    frames = []
    for idx in (0, 120, 260):
        item = ds[idx]
        frames.append(
            {
                "up": _tensor_to_hwc_uint8(item["observation.images.up"]),
                "side": _tensor_to_hwc_uint8(item["observation.images.side"]),
                "state": item["observation.state"].detach().cpu().numpy().astype(np.float32),
            }
        )
    return frames


# ---------------------------------------------------------------------------
# 1. Unmodified VlmPlanner (VQA + NEXT_SUBTASK with closed vocabulary & history)
# ---------------------------------------------------------------------------


@pytest.mark.tt
def test_vlm_planner_vqa_and_subtask(vlm_server_chip2, so101_real_frames):
    allowed_instructions = [
        "pick up the pink lego brick",
        "place the pink lego brick into the transparent box",
        "move arm back to rest position",
    ]
    log_path = REPO_ROOT / ".run" / "test_vlm_planner.jsonl"
    if log_path.exists():
        log_path.unlink()

    planner = VlmPlanner(
        config=PlannerConfig(
            backend="openai",
            model_id="Qwen/Qwen3-VL-4B-Instruct",
            api_base=vlm_server_chip2,
            auto_serve=False,
            temperature=0.0,
            max_new_tokens=256,
            instructions=allowed_instructions,
            camera_key="observation.images.up",
            log_path=str(log_path),
        ),
        robot_type="so101_follower",
    )

    obs0 = {"observation.images.up": so101_real_frames[0]["up"]}
    obs1 = {"observation.images.up": so101_real_frames[1]["up"]}

    # 1a. Visual Question Answering
    t0 = time.perf_counter()
    vqa_reply = planner(
        obs0,
        PolicyQuery(kind=QueryKind.VQA, text="Describe what objects and robot arm you see on the table."),
        task="pink lego brick into the transparent box",
    )
    vqa_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n[VlmPlanner VQA on BH Chip 2] {vqa_ms:.1f}ms -> {vqa_reply.text!r}")
    assert isinstance(vqa_reply.text, str) and len(vqa_reply.text.strip()) > 3

    # 1b. NEXT_SUBTASK turn 1 (no history) -> must match closed vocabulary
    t0 = time.perf_counter()
    sub1 = planner(
        obs0,
        PolicyQuery(
            kind=QueryKind.NEXT_SUBTASK,
            text="Put the pink lego brick into the transparent box.",
            history=(),
        ),
        task="Put the pink lego brick into the transparent box.",
    )
    sub1_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[VlmPlanner SUBTASK #1 on BH Chip 2] {sub1_ms:.1f}ms -> {sub1.text!r} ({sub1.detail})")
    assert sub1.text in allowed_instructions or sub1.completed

    # 1c. NEXT_SUBTASK turn 2 (with 1 history pair -> multi-image prompt on Blackhole!)
    t0 = time.perf_counter()
    sub2 = planner(
        obs1,
        PolicyQuery(
            kind=QueryKind.NEXT_SUBTASK,
            text="Put the pink lego brick into the transparent box.",
            history=((obs0, sub1.text),),
        ),
        task=sub1.text,
    )
    sub2_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[VlmPlanner SUBTASK #2 multi-img on BH Chip 2] {sub2_ms:.1f}ms -> {sub2.text!r} ({sub2.detail})")
    assert sub2.text in allowed_instructions or sub2.completed
    assert log_path.exists() and len(log_path.read_text().strip().splitlines()) == 3


# ---------------------------------------------------------------------------
# 2. Unmodified `lerobot-annotate` CLI end-to-end against Blackhole VLM server
# ---------------------------------------------------------------------------


@pytest.mark.tt
def test_unmodified_lerobot_annotate_end_to_end(vlm_server_chip2):
    meta = LeRobotDatasetMetadata("lerobot/svla_so101_pickplace")
    src_root = Path(meta.root)

    with tempfile.TemporaryDirectory(prefix="tt_lerobot_annotate_") as tmp_dir:
        ds_root = Path(tmp_dir) / "svla_so101_ep0"
        ds_root.mkdir(parents=True)
        # Symlink immutable videos & meta; copy parquet data shards so lerobot-annotate rewrites safely.
        shutil.copytree(src_root / "data", ds_root / "data")
        shutil.copytree(src_root / "meta", ds_root / "meta")
        os.symlink(src_root / "videos", ds_root / "videos")

        cmd = [
            str(REPO_ROOT / ".venv/bin/lerobot-annotate"),
            f"--root={ds_root}",
            "--vlm.backend=openai",
            f"--vlm.api_base={vlm_server_chip2}",
            "--vlm.auto_serve=false",
            "--vlm.model_id=Qwen/Qwen3-VL-4B-Instruct",
            "--vlm.temperature=0.2",
            "--vlm.max_new_tokens=512",
            "--vlm.client_concurrency=1",
            "--executor.episode_parallelism=1",
            "--only_episodes=[0]",
            "--plan.n_task_rephrasings=3",
            "--plan.frames_per_second=1.0",
            "--interjections.max_interjections_per_episode=1",
            "--vqa.vqa_emission_hz=0.25",
            "--vqa.restrict_to_default_camera=true",
        ]
        t0 = time.perf_counter()
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=600)
        elapsed_s = time.perf_counter() - t0
        print(f"\n[lerobot-annotate on BH Chip 2] rc={res.returncode} elapsed={elapsed_s:.1f}s")
        if res.returncode != 0:
            print("STDOUT:\n", res.stdout[-3000:])
            print("STDERR:\n", res.stderr[-3000:])
        assert res.returncode == 0, f"lerobot-annotate failed (rc={res.returncode})"

        parquet_files = sorted((ds_root / "data").rglob("*.parquet"))
        assert parquet_files, "No parquet shards found"
        df = pd.read_parquet(parquet_files[0])
        assert "language_persistent" in df.columns, f"Missing language_persistent column: {df.columns.tolist()}"
        assert "language_events" in df.columns, f"Missing language_events column: {df.columns.tolist()}"

        ep0 = df[df["episode_index"] == 0]
        non_empty_pers = sum(
            1 for v in ep0["language_persistent"] if v is not None and len(v) > 0
        )
        non_empty_ev = sum(
            1 for v in ep0["language_events"] if v is not None and len(v) > 0
        )
        print(
            f"[lerobot-annotate parquet] ep0 rows={len(ep0)} "
            f"language_persistent_nonempty={non_empty_pers} language_events_nonempty={non_empty_ev}"
        )
        assert non_empty_pers > 0, "Expected non-empty language_persistent annotations on episode 0"
        assert non_empty_ev > 0, "Expected non-empty language_events annotations on episode 0"


# ---------------------------------------------------------------------------
# 3. Simultaneous Dual-Chip System 2 (Chip 2 VLM) + System 1 (Chip 0 PolicyServer)
# ---------------------------------------------------------------------------


@pytest.mark.tt
def test_simultaneous_system2_chip2_and_system1_chip0(vlm_server_chip2, so101_real_frames):
    if not SMOLVLA_CKPT.is_dir():
        pytest.skip(f"Phase 2 SmolVLA checkpoint not found at {SMOLVLA_CKPT}")

    zenoh_port = _free_tcp_port()
    zenoh_endpoint = f"tcp/127.0.0.1:{zenoh_port}"

    with tempfile.TemporaryDirectory(prefix="tt_sys1_cfg_") as tmp_dir:
        cfg_path = Path(tmp_dir) / "smolvla_chip0.yaml"
        cfg_dict = {
            "deployment": "smolvla-so101-bh-sys1",
            "robot_type": "so101_follower",
            "semantics": "so101-degrees-v1",
            "model": {"repo_or_path": str(SMOLVLA_CKPT), "device": "cpu"},
            "execution": {
                "supported_modes": ["chunk"],
                "action_fps": 30.0,
                "action_deadline_s": 10.0,
                "idle_timeout_s": 15.0,
                "warmup_calls": 1,
            },
            "zenoh": {
                "mode": "peer",
                "listen_endpoints": [zenoh_endpoint],
                "connect_endpoints": [],
            },
            "features": [
                {
                    "name": "observation.state",
                    "shape": [6],
                    "dtype": "float32",
                    "names": SO101_JOINTS,
                    "semantics": "so101-degrees-v1",
                },
                {
                    "name": "observation.images.camera1",
                    "shape": [480, 640, 3],
                    "dtype": "uint8",
                    "kind": "rgb",
                    "semantics": "rgb-up-v1",
                },
                {
                    "name": "observation.images.camera2",
                    "shape": [480, 640, 3],
                    "dtype": "uint8",
                    "kind": "rgb",
                    "semantics": "rgb-side-v1",
                },
            ],
            "action_feature": {
                "name": "action",
                "shape": [6],
                "dtype": "float32",
                "names": SO101_JOINTS,
                "semantics": "so101-degrees-v1",
            },
        }
        cfg_path.write_text(yaml.safe_dump(cfg_dict))

        sys1_log = REPO_ROOT / ".run" / "test_sys1_chip0.log"
        sys1_log_f = sys1_log.open("w")
        sys1_cmd = (
            f"source {REPO_ROOT}/scripts/tt_env.sh 1chip 0 && "
            f"source {REPO_ROOT}/.venv/bin/activate && "
            f"exec tt-lerobot-policy-server --config_path={cfg_path}"
        )
        sys1_proc = subprocess.Popen(
            ["bash", "-lc", sys1_cmd],
            cwd=str(REPO_ROOT),
            stdout=sys1_log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        # Wait for Zenoh PolicyServer on Chip 0 to become connectable
        client = None
        engine = None
        try:
            client_cfg = RemoteInferenceConfig(
                endpoint=zenoh_endpoint,
                deployment="smolvla-so101-bh-sys1",
                semantics="so101-degrees-v1",
                mode=ExecutionMode.CHUNK,
                action_timeout_s=10.0,
                startup_timeout_s=5.0,
            )
            deadline = time.monotonic() + 180.0
            last_err = None
            while time.monotonic() < deadline:
                if sys1_proc.poll() is not None:
                    sys1_log_f.flush()
                    raise RuntimeError(
                        f"System 1 policy server exited early rc={sys1_proc.returncode}:\n"
                        f"{sys1_log.read_text()[-4000:]}"
                    )
                try:
                    client = RemoteClient.connect(client_cfg)
                    break
                except Exception as e:
                    last_err = e
                    time.sleep(1.5)
            if client is None:
                raise TimeoutError(f"Could not connect to System 1 PolicyServer on Chip 0: {last_err}")

            caps = client.capabilities
            client.admit(
                features=caps.features,
                action_feature=caps.action_feature,
                semantics=client_cfg.semantics,
                action_interval=caps.action_interval,
                mode=ExecutionMode.CHUNK,
            )
            # --- Phase A: System 2 (Chip 2) plans subtask -> System 1 (Chip 0) executes 10 steps ---
            allowed_instructions = [
                "pink lego brick into the transparent box",
                "pick up the pink lego brick",
                "place the pink lego brick into the transparent box",
            ]
            planner = VlmPlanner(
                config=PlannerConfig(
                    backend="openai",
                    model_id="Qwen/Qwen3-VL-4B-Instruct",
                    api_base=vlm_server_chip2,
                    auto_serve=False,
                    temperature=0.0,
                    max_new_tokens=256,
                    instructions=allowed_instructions,
                    camera_key="observation.images.up",
                ),
                robot_type="so101_follower",
            )

            f0 = so101_real_frames[0]
            subtask_reply = planner(
                {"observation.images.up": f0["up"]},
                PolicyQuery(
                    kind=QueryKind.NEXT_SUBTASK,
                    text="Put the pink lego brick into the transparent box.",
                    history=(),
                ),
                task="Put the pink lego brick into the transparent box.",
            )
            assert subtask_reply.text in allowed_instructions
            print(f"\n[Dual-Chip Sys2 Chip 2 -> Sys1 Chip 0] Subtask 1: {subtask_reply.text!r}")

            engine = RemoteInferenceEngine(client, client_cfg, task=subtask_reply.text)
            interpolator = ActionInterpolator(multiplier=1)
            engine.start()
            engine.resume()

            def _make_sys1_obs(frame: dict[str, Any]) -> dict[str, Any]:
                return {
                    "observation.state": frame["state"],
                    "observation.images.camera1": frame["up"],
                    "observation.images.camera2": frame["side"],
                }

            sys1_actions_1: list[np.ndarray] = []
            deadline_a = time.monotonic() + 20.0
            while len(sys1_actions_1) < 10 and time.monotonic() < deadline_a:
                engine.submit_observation(_make_sys1_obs(f0), capture_time=time.monotonic())
                dispatch_tick(
                    engine,
                    interpolator,
                    send=lambda act: sys1_actions_1.append(act.detach().cpu().numpy().copy()),
                    hold=lambda: None,
                )
                time.sleep(1.0 / 30.0)
            assert len(sys1_actions_1) >= 10, f"Expected >= 10 System 1 actions, got {len(sys1_actions_1)}"
            assert all(np.isfinite(a).all() for a in sys1_actions_1)

            # --- Phase B: TRUE SIMULTANEOUS EXECUTION (Chip 2 VLM & Chip 0 Policy IN PARALLEL) ---
            f1 = so101_real_frames[1]
            sys2_res: dict[str, Any] = {}
            sys1_res: dict[str, Any] = {}

            def _run_sys2():
                t0 = time.perf_counter()
                rep = planner(
                    {"observation.images.up": f1["up"]},
                    PolicyQuery(
                        kind=QueryKind.NEXT_SUBTASK,
                        text="Put the pink lego brick into the transparent box.",
                        history=(({"observation.images.up": f0["up"]}, subtask_reply.text),),
                    ),
                    task=subtask_reply.text,
                )
                sys2_res["reply"] = rep
                sys2_res["ms"] = (time.perf_counter() - t0) * 1000.0

            def _run_sys1():
                t0 = time.perf_counter()
                actions: list[np.ndarray] = []
                # Force a fresh Blackhole SmolVLA chunk generation on Chip 0 while Chip 2
                # simultaneously runs Qwen3-VL-4B!
                engine.set_task(subtask_reply.text + " carefully")
                deadline_b = time.monotonic() + 25.0
                while len(actions) < 10 and time.monotonic() < deadline_b:
                    engine.submit_observation(_make_sys1_obs(f1), capture_time=time.monotonic())
                    dispatch_tick(
                        engine,
                        interpolator,
                        send=lambda act: actions.append(act.detach().cpu().numpy().copy()),
                        hold=lambda: None,
                    )
                    time.sleep(1.0 / 30.0)
                sys1_res["actions"] = actions
                sys1_res["ms"] = (time.perf_counter() - t0) * 1000.0

            t2 = threading.Thread(target=_run_sys2)
            t1 = threading.Thread(target=_run_sys1)
            t_par0 = time.perf_counter()
            t2.start()
            t1.start()
            t2.join(timeout=60.0)
            t1.join(timeout=60.0)
            par_ms = (time.perf_counter() - t_par0) * 1000.0

            assert "reply" in sys2_res, "System 2 concurrent call failed"
            assert "actions" in sys1_res and len(sys1_res["actions"]) >= 10, "System 1 concurrent call failed"
            assert all(np.isfinite(a).all() for a in sys1_res["actions"])
            print(
                f"[Simultaneous Dual-Chip QuietBox 2] wall={par_ms:.1f}ms | "
                f"Sys2(Chip 2)={sys2_res['ms']:.1f}ms -> {sys2_res['reply'].text!r} | "
                f"Sys1(Chip 0)={sys1_res['ms']:.1f}ms -> {len(sys1_res['actions'])} actions"
            )
            assert sys2_res["reply"].text in allowed_instructions or sys2_res["reply"].completed
        finally:
            if engine is not None:
                engine.stop()
            if client is not None:
                client.close()
            _stop_proc(sys1_proc)
            sys1_log_f.close()
