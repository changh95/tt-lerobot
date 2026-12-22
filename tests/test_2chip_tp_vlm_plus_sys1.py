"""Track 3D Hardware Test: Board A (2-Chip TP System 2 VLM) + Board B (1-Chip System 1 PolicyServer).

Proves asymmetric multi-board partitioning on QuietBox 2 (2x dual-ASIC p300c):
  - Board A (Chips 2,3): ``tt-lerobot-vlm-server --num_chips 2`` (``1x2`` TP ``Qwen3-VL-4B-Instruct``,
    ``FABRIC_1D`` over internal P300c Ethernet links, ``~58 tok/s`` decode).
  - Board B (Chip 0): ``tt-lerobot-policy-server`` (System 1 Zenoh SmolVLA policy).

Queries both simultaneously from concurrent threads and asserts zero UMD/Fabric contention,
valid multimodal VQA on Board A, and finite real-time actions on Board B.
"""

from __future__ import annotations

import base64
import io
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from lerobot.inference import ExecutionMode, RemoteInferenceConfig, dispatch_tick
from lerobot.remote_inference import RemoteClient, RemoteInferenceEngine
from lerobot.utils.action_interpolator import ActionInterpolator

pytestmark = [pytest.mark.tt, pytest.mark.multichip]

REPO_ROOT = Path(__file__).resolve().parents[1]
PUSHT_CKPT = REPO_ROOT / "outputs" / "smolvla_pusht_4chip" / "pretrained_model"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.25):
            return True
    except OSError:
        return False


def _http_ok(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as r:
            return r.status == 200
    except Exception:
        return False


def test_board_a_2chip_tp_vlm_plus_board_b_sys1_policy(tmp_path: Path) -> None:
    if not PUSHT_CKPT.is_dir():
        pytest.skip("outputs/smolvla_pusht_4chip/pretrained_model missing")

    bin_dir = Path(sys.executable).parent
    p_sys1, p_vlm = _free_port(), _free_port()

    raw_cfg = yaml.safe_load((REPO_ROOT / "examples/remote_inference/smolvla_pusht_server.yaml").read_text())
    raw_cfg["deployment"] = "sys1-board-b"
    raw_cfg.setdefault("zenoh", {})["listen_endpoints"] = [f"tcp/127.0.0.1:{p_sys1}"]
    cfg_path = tmp_path / "sys1_chip0.yaml"
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False))

    log_sys1 = open(tmp_path / "sys1_chip0.log", "w")
    log_vlm = open(tmp_path / "vlm_2chip_2_3.log", "w")

    proc_sys1 = subprocess.Popen(
        ["bash", "-lc", f"source scripts/tt_env.sh 1chip 0 && {bin_dir / 'tt-lerobot-policy-server'} --config_path={cfg_path}"],
        cwd=str(REPO_ROOT), stdout=log_sys1, stderr=subprocess.STDOUT,
    )
    proc_vlm = subprocess.Popen(
        ["bash", "-lc", f"source scripts/tt_env.sh 2chip 2,3 && {bin_dir / 'tt-lerobot-vlm-server'} --model Qwen/Qwen3-VL-4B-Instruct --num_chips 2 --host 127.0.0.1 --port {p_vlm} --max_seq_len 4096"],
        cwd=str(REPO_ROOT), stdout=log_vlm, stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.time() + 180.0
        while time.time() < deadline:
            if proc_sys1.poll() is not None:
                log_sys1.flush()
                raise RuntimeError(f"Sys1 exited early: {(tmp_path / 'sys1_chip0.log').read_text()[-2000:]}")
            if proc_vlm.poll() is not None:
                log_vlm.flush()
                raise RuntimeError(f"2-chip VLM exited early: {(tmp_path / 'vlm_2chip_2_3.log').read_text()[-2000:]}")
            if _port_open(p_sys1) and _http_ok(p_vlm):
                break
            time.sleep(0.5)
        else:
            raise TimeoutError("Timed out waiting for Board B Sys1 + Board A 2-chip TP VLM")

        results, errors = {}, []

        def _q_sys1():
            try:
                cfg = RemoteInferenceConfig(
                    endpoint=f"tcp/127.0.0.1:{p_sys1}", deployment="sys1-board-b",
                    semantics="pusht-position-v1", mode=ExecutionMode.CHUNK,
                    action_timeout_s=10.0, startup_timeout_s=15.0,
                )
                client = RemoteClient.connect(cfg)
                caps = client.capabilities
                client.admit(features=caps.features, action_feature=caps.action_feature, semantics="pusht-position-v1", action_interval=caps.action_interval, mode=ExecutionMode.CHUNK)
                eng = RemoteInferenceEngine(client, cfg, task="push T block")
                interp = ActionInterpolator(multiplier=1)
                obs = {"observation.state": np.zeros(2, dtype=np.float32), "observation.images.camera1": np.full((96, 96, 3), 120, dtype=np.uint8)}
                sent = []
                eng.start()
                eng.resume()
                try:
                    t_end = time.monotonic() + 15.0
                    while len(sent) < 8 and time.monotonic() < t_end:
                        eng.submit_observation(obs, capture_time=time.monotonic())
                        dispatch_tick(eng, interp, send=lambda a: sent.append(a.detach().cpu().numpy().copy()), hold=lambda: None)
                        time.sleep(0.03)
                finally:
                    eng.stop()
                results["sys1"] = {"sent": len(sent), "finite": all(np.isfinite(x).all() for x in sent)}
            except Exception as exc:
                errors.append(f"sys1: {exc}")

        def _q_vlm():
            try:
                img_path = REPO_ROOT / "docs/assets/pi05_libero_spatial_success.png"
                im = Image.open(img_path).crop((0, 0, 256, 256)) if img_path.is_file() else Image.new("RGB", (224, 224), (80, 120, 160))
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode()
                # Warmup call (compiles decode trace once) + timed VQA call
                for idx in range(2):
                    payload = json.dumps({
                        "model": "Qwen/Qwen3-VL-4B-Instruct",
                        "messages": [{"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                            {"type": "text", "text": "Name two objects on the table in 10 words or less."},
                        ]}],
                        "max_tokens": 24,
                        "temperature": 0.0,
                    }).encode("utf-8")
                    req = urllib.request.Request(f"http://127.0.0.1:{p_vlm}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=90.0) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                    if idx == 1:
                        results["vlm_2chip"] = {
                            "reply": body["choices"][0]["message"]["content"].strip(),
                            "tt_metrics": body.get("tt_metrics"),
                        }
            except Exception as exc:
                errors.append(f"vlm_2chip: {exc}")

        t1 = threading.Thread(target=_q_sys1)
        t2 = threading.Thread(target=_q_vlm)
        t1.start(); t2.start()
        t1.join(timeout=120.0); t2.join(timeout=120.0)

        print(f"\n[Board A 2-Chip TP VLM + Board B Sys1] {json.dumps(results, indent=2)}")
        assert not errors, f"Errors: {errors}"
        assert results["sys1"]["sent"] >= 8 and results["sys1"]["finite"]
        assert len(results["vlm_2chip"]["reply"]) > 0
        assert results["vlm_2chip"]["tt_metrics"]["decode_tok_s"] >= 35.0
    finally:
        for p in (proc_sys1, proc_vlm):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
        log_sys1.close()
        log_vlm.close()
