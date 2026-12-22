"""Milestone 2 Hardware Test: Live ``changh95/tt-pi-0.5`` 53 ms Megakernel in LeRobot + Zenoh.

Verifies:
  1. Live ``tt-lerobot-policy-server`` CLI subprocess running with ``TT_LEROBOT_ENGINE=megakernel``
     serving our 4-chip Blackhole-trained 3.3B π0.5 SO-101 checkpoint over Zenoh to unmodified
     LeRobot ``RemoteClient`` + ``RemoteInferenceEngine``.
  2. Direct ``attach_tt_inference(policy, engine="megakernel")`` parity vs PyTorch FP32 on real
     SO-101 frames (including transparent ``empty_cameras=1`` masking) and warm latency (~55 ms).

Run on QuietBox 2 chip 0:
  source scripts/tt_env.sh 1chip 0
  pytest tests/test_pi05_megakernel_live.py -v -s
"""

from __future__ import annotations

import copy
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.inference import ExecutionMode, FeatureSpec, RemoteInferenceConfig, dispatch_tick
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.remote_inference import RemoteClient, RemoteInferenceEngine
from lerobot.transport import ZenohConfig, ZenohTransport
from lerobot.utils.action_interpolator import ActionInterpolator

from tt_lerobot.serve import attach_tt_inference

PI05_CKPT = Path("outputs/pi05_so101_4chip_lora_rtc/pretrained_model")
SO101_JOINTS = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    ac = af - af.mean()
    bc = bf - bf.mean()
    denom = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf, atol=1e-5) else 0.0
    return float(np.dot(ac, bc) / denom)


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


# Run subprocess CLI test BEFORE opening any in-process UMD cluster on the same chip
# (UMD holds CHIP_IN_USE_<id>_PCIe for the lifetime of the process).
@pytest.mark.tt
def test_1_pi05_megakernel_live_zenoh_policy_server(tmp_path: Path):
    if not PI05_CKPT.is_dir():
        pytest.skip(f"Blackhole-trained π0.5 checkpoint not found at {PI05_CKPT}")

    port = _free_tcp_port()
    cfg_yaml = tmp_path / "pi05_mk_test.yaml"
    cfg_yaml.write_text(
        f"""
deployment: pi05-so101-mk-test
robot_type: so101_follower
semantics: so101-degrees-v1
model:
  repo_or_path: {PI05_CKPT.resolve()}
  device: cpu
execution:
  supported_modes: [chunk]
  action_fps: 30.0
  action_deadline_s: 5.0
  idle_timeout_s: 15.0
  warmup_calls: 2
zenoh:
  mode: peer
  listen_endpoints: [tcp/127.0.0.1:{port}]
  connect_endpoints: []
features:
  - name: observation.state
    shape: [6]
    dtype: float32
    names: {list(SO101_JOINTS)}
    semantics: so101-degrees-v1
  - name: observation.images.base_0_rgb
    shape: [480, 640, 3]
    dtype: uint8
    kind: rgb
    semantics: rgb-base-v1
  - name: observation.images.left_wrist_0_rgb
    shape: [480, 640, 3]
    dtype: uint8
    kind: rgb
    semantics: rgb-wrist-v1
action_feature:
  name: action
  shape: [6]
  dtype: float32
  names: {list(SO101_JOINTS)}
  semantics: so101-degrees-v1
"""
    )

    log_path = tmp_path / "server.log"
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["TT_LEROBOT_ENGINE"] = "megakernel"
    env.setdefault("PI05_DISPATCH", "tensix")
    server_bin = str(Path(sys.executable).parent / "tt-lerobot-policy-server")
    log_fh = open(log_path, "w")
    proc = subprocess.Popen(
        [server_bin, f"--config_path={cfg_yaml}"],
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.time() + 180.0
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                log_fh.flush()
                raise RuntimeError(f"PolicyServer exited early (rc={proc.returncode}):\n" + log_path.read_text())
            if _port_open("127.0.0.1", port):
                ready = True
                break
            time.sleep(0.5)
        assert ready, "Timed out waiting for megakernel PolicyServer:\n" + log_path.read_text()

        endpoint = f"tcp/127.0.0.1:{port}"
        client_cfg = RemoteInferenceConfig(
            endpoint=endpoint,
            deployment="pi05-so101-mk-test",
            semantics="so101-degrees-v1",
            mode=ExecutionMode.CHUNK,
            action_timeout_s=5.0,
            startup_timeout_s=15.0,
        )
        client = RemoteClient.connect(client_cfg)
        caps = client.capabilities
        client.admit(
            features=caps.features,
            action_feature=caps.action_feature,
            semantics=client_cfg.semantics,
            action_interval=caps.action_interval,
            mode=ExecutionMode.CHUNK,
        )
        engine = RemoteInferenceEngine(
            client,
            client_cfg,
            task="Pick up the pink lego brick and place it in the box",
        )
        interpolator = ActionInterpolator(multiplier=1)
        sent_actions: list[np.ndarray] = []
        held_ticks = 0
        engine.start()
        engine.resume()
        try:
            rng = np.random.default_rng(7)
            obs = {
                "observation.state": np.zeros(6, dtype=np.float32),
                "observation.images.base_0_rgb": rng.integers(0, 255, (480, 640, 3), dtype=np.uint8),
                "observation.images.left_wrist_0_rgb": rng.integers(0, 255, (480, 640, 3), dtype=np.uint8),
            }
            t0 = time.perf_counter()
            first_action_ms = None
            deadline = time.monotonic() + 10.0
            while len(sent_actions) < 15 and time.monotonic() < deadline:
                engine.submit_observation(obs, capture_time=time.monotonic())
                res = dispatch_tick(
                    engine,
                    interpolator,
                    send=lambda act: sent_actions.append(act.detach().cpu().numpy().copy()),
                    hold=lambda: None,
                )
                if res is None:
                    held_ticks += 1
                elif first_action_ms is None:
                    first_action_ms = (time.perf_counter() - t0) * 1000.0
                time.sleep(1.0 / 30.0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            print(
                f"\n[megakernel zenoh] Dispatched {len(sent_actions)} SO-101 actions over Zenoh "
                f"(first_chunk={first_action_ms:.1f}ms, total={elapsed_ms:.1f}ms, held_ticks={held_ticks}, "
                f"first={sent_actions[0].round(3).tolist()})"
            )
            assert len(sent_actions) >= 15
            assert all(np.isfinite(a).all() for a in sent_actions)
        finally:
            engine.stop()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_fh.close()


@pytest.mark.tt
def test_2_pi05_megakernel_direct_parity_and_speed():
    if not PI05_CKPT.is_dir():
        pytest.skip(f"Blackhole-trained π0.5 checkpoint not found at {PI05_CKPT}")

    pt_policy = PI05Policy.from_pretrained(PI05_CKPT).to("cpu").eval()
    pre, _ = make_pre_post_processors(
        policy_cfg=pt_policy.config,
        pretrained_path=PI05_CKPT,
        preprocessor_overrides={
            "device_processor": {"device": "cpu"},
            "rename_observations_processor": {"rename_map": {}},
        },
    )

    ds = LeRobotDataset("lerobot/svla_so101_pickplace", episodes=[0])
    sample = ds[10]
    raw_obs = {
        "observation.state": sample["observation.state"].unsqueeze(0).float(),
        "observation.images.base_0_rgb": sample["observation.images.up"].unsqueeze(0).float(),
        "observation.images.left_wrist_0_rgb": sample["observation.images.side"].unsqueeze(0).float(),
        "task": [str(sample.get("task", "Pick up the pink lego brick and place it in the box"))],
    }
    proc_obs = pre(copy.deepcopy(raw_obs))
    rng = np.random.default_rng(2026)
    fixed_noise = torch.from_numpy(rng.standard_normal((1, 50, 32)).astype(np.float32))

    with torch.no_grad():
        pt_chunk = pt_policy.predict_action_chunk(copy.deepcopy(proc_obs), noise=fixed_noise.clone()).numpy()

    adapter = attach_tt_inference(pt_policy, engine="megakernel")
    try:
        # Warmup (compile + Metal trace capture)
        with torch.no_grad():
            tt_chunk = pt_policy.predict_action_chunk(copy.deepcopy(proc_obs), noise=fixed_noise.clone()).numpy()

        times_ms = []
        for _ in range(10):
            t0 = time.perf_counter()
            with torch.no_grad():
                tt_chunk = pt_policy.predict_action_chunk(copy.deepcopy(proc_obs), noise=fixed_noise.clone()).numpy()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        times_ms.sort()
        med_ms = times_ms[len(times_ms) // 2]
        score = _pcc(pt_chunk, tt_chunk)
        mae = float(np.abs(pt_chunk - tt_chunk).mean())
        print(
            f"\n[megakernel direct real SO-101] shape={tt_chunk.shape} PCC={score:.6f} MAE={mae:.6f} "
            f"median={med_ms:.2f}ms min={times_ms[0]:.2f}ms ({1000.0/med_ms:.1f} Hz)"
        )
        assert np.isfinite(tt_chunk).all()
        assert score > 0.999, f"Expected real SO-101 megakernel PCC > 0.999, got {score:.6f}"
        assert med_ms < 70.0, f"Expected warm megakernel median < 70 ms, got {med_ms:.2f} ms"
    finally:
        adapter.close()
