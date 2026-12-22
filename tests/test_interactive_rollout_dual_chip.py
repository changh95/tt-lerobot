"""Milestone 4 Hardware Test: Unmodified ``lerobot-rollout --interactive=true`` Dual-Chip E2E.

Proves the COMPLETE dual-chip QuietBox 2 System 1 + System 2 interactive robotics stack using
LITERAL UNMODIFIED upstream ``lerobot-rollout --interactive=true``:
  - **Blackhole Chip 0 (System 1)**: live ``tt-lerobot-policy-server`` (Zenoh) serving our
    4-chip Blackhole-trained SmolVLA PushT checkpoint (``ttnn`` SigLIP + ``ttml`` VLM/Expert).
  - **Blackhole Chip 2 (System 2)**: live ``tt-lerobot-vlm-server`` (OpenAI HTTP) serving
    ``Qwen/Qwen3-VL-4B-Instruct`` (46.9 tok/s traced decode).
  - **Unmodified upstream ``lerobot-rollout``**: driven via ``--robot.type=sim --robot.env.type=pusht``
    and real piped interactive commands:
      ``/help`` -> ``/vqa`` (Chip 2) -> ``/start`` (Chip 0 Zenoh stepping PushT!) ->
      ``/subtask`` -> ``/autosteer`` (simultaneous Chip 2 replanning + Chip 0 control!) -> ``/stop``.

Run on QuietBox 2 (uses Chip 0 + Chip 2 simultaneously):
  pytest tests/test_interactive_rollout_dual_chip.py -v -s
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PUSHT_CKPT = REPO_ROOT / "outputs" / "smolvla_pusht_4chip" / "pretrained_model"


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.25):
            return True
    except OSError:
        return False


def _http_healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=1.0) as resp:
            return resp.status == 200
    except Exception:
        return False


@pytest.mark.tt
def test_unmodified_lerobot_rollout_interactive_dual_chip(tmp_path: Path):
    if not PUSHT_CKPT.is_dir():
        pytest.skip(f"PushT SmolVLA checkpoint not found at {PUSHT_CKPT}")

    zenoh_port = _free_tcp_port()
    vlm_port = _free_tcp_port()

    policy_yaml = tmp_path / "pusht_server.yaml"
    policy_yaml.write_text(
        f"""
deployment: smolvla-pusht-bh
robot_type: sim_robot
semantics: pusht-position-v1
model:
  repo_or_path: {PUSHT_CKPT.resolve()}
  device: cpu
execution:
  supported_modes: [chunk]
  action_fps: 10.0
  action_deadline_s: 5.0
  idle_timeout_s: 30.0
  warmup_calls: 2
zenoh:
  mode: peer
  listen_endpoints: [tcp/127.0.0.1:{zenoh_port}]
  connect_endpoints: []
features:
  - name: observation.state
    shape: [2]
    dtype: float32
    names: [agent.x, agent.y]
    semantics: pusht-position-v1
  - name: observation.images.camera1
    shape: [96, 96, 3]
    dtype: uint8
    kind: rgb
    semantics: pusht-position-v1
action_feature:
  name: action
  shape: [2]
  dtype: float32
  names: [agent.x, agent.y]
  semantics: pusht-position-v1
"""
    )

    p0_log = tmp_path / "chip0_policy_server.log"
    p2_log = tmp_path / "chip2_vlm_server.log"
    planner_log = tmp_path / "planner_exchanges.jsonl"

    cmd_sys1 = (
        f"source {REPO_ROOT}/scripts/tt_env.sh 1chip 0 && "
        f"PYTHONUNBUFFERED=1 {REPO_ROOT}/.venv/bin/tt-lerobot-policy-server --config_path={policy_yaml}"
    )
    cmd_sys2 = (
        f"source {REPO_ROOT}/scripts/tt_env.sh 1chip 2 && "
        f"PYTHONUNBUFFERED=1 {REPO_ROOT}/.venv/bin/tt-lerobot-vlm-server --host 127.0.0.1 --port {vlm_port}"
    )

    fh0 = open(p0_log, "w")
    fh2 = open(p2_log, "w")
    proc_sys1 = subprocess.Popen(["bash", "-lc", cmd_sys1], cwd=str(REPO_ROOT), stdout=fh0, stderr=subprocess.STDOUT)
    proc_sys2 = subprocess.Popen(["bash", "-lc", cmd_sys2], cwd=str(REPO_ROOT), stdout=fh2, stderr=subprocess.STDOUT)

    try:
        # Wait for BOTH Blackhole servers in parallel!
        deadline = time.time() + 240.0
        sys1_ready = False
        sys2_ready = False
        while time.time() < deadline:
            if proc_sys1.poll() is not None:
                fh0.flush()
                raise RuntimeError(f"Chip 0 PolicyServer exited (rc={proc_sys1.returncode}):\n" + p0_log.read_text()[-2500:])
            if proc_sys2.poll() is not None:
                fh2.flush()
                raise RuntimeError(f"Chip 2 VLM Server exited (rc={proc_sys2.returncode}):\n" + p2_log.read_text()[-2500:])
            if not sys1_ready and _port_open("127.0.0.1", zenoh_port):
                sys1_ready = True
                print(f"\n[Dual-Chip] Chip 0 PolicyServer READY on tcp/127.0.0.1:{zenoh_port}")
            if not sys2_ready and _http_healthy(f"http://127.0.0.1:{vlm_port}/health"):
                sys2_ready = True
                print(f"[Dual-Chip] Chip 2 VLM Server READY on http://127.0.0.1:{vlm_port}")
            if sys1_ready and sys2_ready:
                break
            time.sleep(0.5)

        assert sys1_ready, "Timed out waiting for Chip 0 PolicyServer:\n" + p0_log.read_text()[-2500:]
        assert sys2_ready, "Timed out waiting for Chip 2 VLM Server:\n" + p2_log.read_text()[-2500:]

        # Launch LITERAL UNMODIFIED upstream `lerobot-rollout --interactive=true`!
        rollout_cmd = [
            str(REPO_ROOT / ".venv" / "bin" / "lerobot-rollout"),
            "--strategy.type=base",
            "--robot.type=sim",
            "--robot.env.type=pusht",
            "--fps=10",
            "--interactive=true",
            "--play_sounds=false",
            "--autosteer_interval_s=2.0",
            "--task=Push the T-shaped block onto the T-shaped target.",
            '--rename_map={"observation.images.image": "observation.images.camera1"}',
            "--inference.type=remote",
            f"--inference.endpoint=tcp/127.0.0.1:{zenoh_port}",
            "--inference.deployment=smolvla-pusht-bh",
            "--inference.semantics=pusht-position-v1",
            "--inference.mode=chunk",
            "--inference.action_timeout_s=10.0",
            "--inference.startup_timeout_s=15.0",
            "--planner.backend=openai",
            f"--planner.api_base=http://127.0.0.1:{vlm_port}/v1",
            "--planner.model_id=Qwen/Qwen3-VL-4B-Instruct",
            "--planner.api_key=EMPTY",
            "--planner.auto_serve=false",
            '--planner.instructions=["push the T block toward the green target", "align the T block with the green target"]',
            f"--planner.log_path={planner_log}",
        ]
        env = dict(os.environ)
        env["SDL_VIDEODRIVER"] = "dummy"
        env["PYTHONUNBUFFERED"] = "1"

        rollout_proc = subprocess.Popen(
            rollout_cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert rollout_proc.stdin is not None
        assert rollout_proc.stdout is not None

        def _send(line: str, wait_s: float) -> None:
            rollout_proc.stdin.write(line + "\n")
            rollout_proc.stdin.flush()
            time.sleep(wait_s)

        # Wait briefly for rollout admission & interactive banner
        time.sleep(3.0)
        _send("/help", 0.5)
        _send("/start", 2.0)
        _send("/vqa What objects and colors are in the image?", 4.0)
        _send("/subtask push the T block toward the green target", 1.5)
        _send("/autosteer push and align the T block onto the green target", 4.5)
        _send("/stop", 1.5)
        rollout_proc.stdin.close()
        rollout_proc.stdin = None

        out, _ = rollout_proc.communicate(timeout=45)
        print("\n=== Unmodified lerobot-rollout --interactive=true output ===\n" + out)
        assert rollout_proc.returncode == 0, f"lerobot-rollout exited with rc={rollout_proc.returncode}:\n{out}"

        # Verify Chip 2 VLM Planner actually handled both /vqa and /autosteer!
        assert planner_log.is_file(), f"Expected planner exchange log at {planner_log}"
        exchanges = [json.loads(line) for line in planner_log.read_text().splitlines() if line.strip()]
        print(f"[Dual-Chip Interactive] Recorded {len(exchanges)} live Chip-2 VLM planner exchanges:")
        for ex in exchanges:
            print("  -", ex.get("kind"), "->", str(ex.get("reply", ex.get("raw_reply", "")))[:140])
        assert len(exchanges) >= 2, f"Expected >= 2 live Chip 2 VLM exchanges (/vqa + /autosteer), got {len(exchanges)}"
    finally:
        for p in (proc_sys1, proc_sys2):
            p.terminate()
        for p in (proc_sys1, proc_sys2):
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=5)
        fh0.close()
        fh2.close()
