"""Priority 2 End-to-End Tests: Blackhole KV-Cached Inference & Live Zenoh PolicyServer + RTC(trained).

Tests the full closed loop:
  Blackhole-trained checkpoint (Phase 2 SmolVLA & Phase 3 π0.5 LoRA+RTC)
    -> Blackhole TT inference engine (KV-cached Euler denoising + RTC hard-prefix conditioning)
    -> Unmodified LeRobot PolicyRunner + SessionWorker + PolicyServer (Zenoh)
    -> Unmodified LeRobot RemoteClient + RemoteInferenceEngine + dispatch_tick

Run on QuietBox 2 chip 0:
  source scripts/tt_env.sh 1chip 0
  pytest tests/test_remote_policy_server.py -v -s
"""

from __future__ import annotations

import copy
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import ttml

from lerobot.inference import (
    ExecutionMode,
    FeatureSpec,
    RemoteInferenceConfig,
    dispatch_tick,
)
from lerobot.policies import RTCConfig
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.remote_inference import (
    ExecutionConfig,
    ModelConfig,
    PolicyServer,
    RemoteClient,
    RemoteInferenceEngine,
    ServerConfig,
    SessionWorker,
)
from lerobot.transport import ZenohConfig, ZenohTransport
from lerobot.utils.action_interpolator import ActionInterpolator

from tt_lerobot.serve import attach_tt_inference
from tt_lerobot.serve.policy_server import load_tt_deployment


SO101_JOINTS = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)

SMOLVLA_CKPT = Path("outputs/smolvla_so101_4chip_lora/pretrained_model")
PI05_RTC_CKPT = Path("outputs/pi05_so101_4chip_lora_rtc/pretrained_model")


def pcc(a: np.ndarray, b: np.ndarray) -> float:
    a_f = a.astype(np.float64).reshape(-1)
    b_f = b.astype(np.float64).reshape(-1)
    a_c = a_f - a_f.mean()
    b_c = b_f - b_f.mean()
    denom = np.linalg.norm(a_c) * np.linalg.norm(b_c)
    if denom == 0.0:
        return 1.0 if np.allclose(a_f, b_f, atol=1e-5) else 0.0
    return float(np.dot(a_c, b_c) / denom)


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module", autouse=True)
def tt_device_1chip():
    ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
    yield
    ttml.close_device_mesh()


# ---------------------------------------------------------------------------
# 1. SmolVLA Inference Parity + Live Zenoh PolicyServer <-> RemoteClient
# ---------------------------------------------------------------------------


@pytest.mark.tt
def test_smolvla_blackhole_inference_and_live_zenoh_server():
    if not SMOLVLA_CKPT.is_dir():
        pytest.skip(f"Phase 2 SmolVLA checkpoint not found at {SMOLVLA_CKPT}")

    # --- Part A: Inference parity vs unmodified PyTorch SmolVLAPolicy ---
    from lerobot.policies.factory import make_pre_post_processors

    pt_policy = SmolVLAPolicy.from_pretrained(SMOLVLA_CKPT).to("cpu").eval()
    pre, _ = make_pre_post_processors(
        policy_cfg=pt_policy.config,
        pretrained_path=SMOLVLA_CKPT,
        preprocessor_overrides={"device_processor": {"device": "cpu"}, "rename_observations_processor": {"rename_map": {}}},
    )

    rng = np.random.default_rng(101)
    raw_obs = {
        "observation.state": torch.from_numpy(rng.standard_normal((1, 6)).astype(np.float32) * 10.0),
        "observation.images.camera1": torch.from_numpy(rng.uniform(0, 1, (1, 3, 256, 256)).astype(np.float32)),
        "observation.images.camera2": torch.from_numpy(rng.uniform(0, 1, (1, 3, 256, 256)).astype(np.float32)),
        "task": ["Pick up the lego block and place it in the box"],
    }
    proc_obs = pre(copy.deepcopy(raw_obs))
    fixed_noise = torch.from_numpy(rng.standard_normal((1, 50, 32)).astype(np.float32))

    with torch.no_grad():
        pt_chunk = pt_policy.predict_action_chunk(copy.deepcopy(proc_obs), noise=fixed_noise.clone()).numpy()

    tt_policy = SmolVLAPolicy.from_pretrained(SMOLVLA_CKPT).to("cpu").eval()
    attach_tt_inference(tt_policy)
    with torch.no_grad():
        # Warmup call
        _ = tt_policy.predict_action_chunk(copy.deepcopy(proc_obs), noise=fixed_noise.clone())
        t0 = time.perf_counter()
        tt_chunk = tt_policy.predict_action_chunk(copy.deepcopy(proc_obs), noise=fixed_noise.clone()).numpy()
        tt_ms = (time.perf_counter() - t0) * 1000.0

    chunk_pcc = pcc(tt_chunk, pt_chunk)
    print(f"\n[SmolVLA BH inference] shape={tt_chunk.shape} pcc={chunk_pcc:.6f} e2e_ms={tt_ms:.1f}ms")
    assert chunk_pcc > 0.995, f"SmolVLA Blackhole inference PCC too low: {chunk_pcc}"

    # --- Part B: Live Zenoh PolicyServer <-> Unmodified RemoteClient + RemoteInferenceEngine ---
    port = _free_tcp_port()
    endpoint = f"tcp/127.0.0.1:{port}"
    server_cfg = ServerConfig(
        deployment="smolvla-so101-bh",
        model=ModelConfig(repo_or_path=str(SMOLVLA_CKPT), device="cpu"),
        execution=ExecutionConfig(supported_modes=["chunk"], action_fps=30.0, warmup_calls=1),
        zenoh=ZenohConfig(mode="peer", listen_endpoints=[endpoint], connect_endpoints=[]),
        semantics="so101-degrees-v1",
        robot_type="so101_follower",
        features=[
            FeatureSpec(
                name="observation.state",
                shape=(6,),
                dtype="float32",
                names=SO101_JOINTS,
                semantics="so101-degrees-v1",
            ),
            FeatureSpec(
                name="observation.images.camera1",
                shape=(480, 640, 3),
                dtype="uint8",
                kind="rgb",
                semantics="rgb-up-v1",
            ),
            FeatureSpec(
                name="observation.images.camera2",
                shape=(480, 640, 3),
                dtype="uint8",
                kind="rgb",
                semantics="rgb-side-v1",
            ),
        ],
        action_feature=FeatureSpec(
            name="action",
            shape=(6,),
            dtype="float32",
            names=SO101_JOINTS,
            semantics="so101-degrees-v1",
        ),
    )

    runner, identity = load_tt_deployment(server_cfg)
    worker = SessionWorker(
        runner,
        deployment=server_cfg.deployment,
        artifact_identity=identity,
        semantics=server_cfg.semantics,
        action_deadline_s=10.0,
    )
    server = PolicyServer(worker, ZenohTransport(server_cfg.zenoh))
    srv_thread = threading.Thread(target=server.serve, daemon=True)
    srv_thread.start()
    time.sleep(0.5)

    try:
        client_cfg = RemoteInferenceConfig(
            endpoint=endpoint,
            deployment="smolvla-so101-bh",
            semantics="so101-degrees-v1",
            mode=ExecutionMode.CHUNK,
            action_timeout_s=10.0,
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
        engine = RemoteInferenceEngine(client, client_cfg, task="Pick up the lego block")
        interpolator = ActionInterpolator(multiplier=1)
        sent_actions = []
        held_count = 0

        engine.start()
        engine.resume()
        try:
            obs = {
                "observation.state": rng.standard_normal((6,)).astype(np.float32) * 10.0,
                "observation.images.camera1": rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8),
                "observation.images.camera2": rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8),
            }
            deadline = time.monotonic() + 15.0
            while len(sent_actions) < 10 and time.monotonic() < deadline:
                engine.submit_observation(obs, capture_time=time.monotonic())
                res = dispatch_tick(
                    engine,
                    interpolator,
                    send=lambda act: sent_actions.append(act.detach().cpu().numpy().copy()),
                    hold=lambda: None,
                )
                if res is None:
                    held_count += 1
                time.sleep(1.0 / 30.0)
        finally:
            engine.stop()

        print(
            f"[SmolVLA Zenoh Live] sent_actions={len(sent_actions)} held_ticks={held_count} "
            f"first_action={sent_actions[0].round(3).tolist()}"
        )
        assert len(sent_actions) >= 10, f"Expected >= 10 dispatched actions over Zenoh, got {len(sent_actions)}"
        assert all(np.isfinite(a).all() for a in sent_actions)
    finally:
        server.stop(reason="test complete")
        srv_thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 2. π0.5 Inference Parity (chunk + RTC trained) + Live Zenoh PolicyServer (rtc_trained)
# ---------------------------------------------------------------------------


@pytest.mark.tt
def test_pi05_blackhole_rtc_trained_and_live_zenoh_server():
    if not PI05_RTC_CKPT.is_dir():
        pytest.skip(f"Phase 3 π0.5 RTC checkpoint not found at {PI05_RTC_CKPT}")

    from lerobot.policies.factory import make_pre_post_processors

    # --- Part A: Inference parity for BOTH chunk & rtc_trained vs unmodified PyTorch PI05Policy ---
    rtc_cfg = RTCConfig(enabled=True, mode="trained", execution_horizon=12)
    pt_policy = PI05Policy.from_pretrained(PI05_RTC_CKPT).to("cpu").eval()
    pt_policy.config.rtc_config = copy.deepcopy(rtc_cfg)
    pt_policy.init_rtc_processor()
    pre, _ = make_pre_post_processors(
        policy_cfg=pt_policy.config,
        pretrained_path=PI05_RTC_CKPT,
        preprocessor_overrides={"device_processor": {"device": "cpu"}, "rename_observations_processor": {"rename_map": {}}},
    )

    rng = np.random.default_rng(202)
    raw_obs = {
        "observation.state": torch.from_numpy(rng.standard_normal((1, 6)).astype(np.float32) * 10.0),
        "observation.images.base_0_rgb": torch.from_numpy(rng.uniform(0, 1, (1, 3, 224, 224)).astype(np.float32)),
        "observation.images.left_wrist_0_rgb": torch.from_numpy(rng.uniform(0, 1, (1, 3, 224, 224)).astype(np.float32)),
        "task": ["Pick up the lego block and place it in the box"],
    }
    proc_obs = pre(copy.deepcopy(raw_obs))
    fixed_noise = torch.from_numpy(rng.standard_normal((1, 50, 32)).astype(np.float32))
    prev_leftover = torch.from_numpy(rng.standard_normal((1, 12, 32)).astype(np.float32) * 0.2)

    with torch.no_grad():
        # Plain chunk (inference_delay=0)
        pt_plain = pt_policy.predict_action_chunk(copy.deepcopy(proc_obs), noise=fixed_noise.clone()).numpy()
        # Trained RTC (inference_delay=4, hard-prefix conditioning!)
        pt_rtc = pt_policy.predict_action_chunk(
            copy.deepcopy(proc_obs),
            noise=fixed_noise.clone(),
            inference_delay=4,
            prev_chunk_left_over=prev_leftover.clone(),
            execution_horizon=12,
        ).numpy()

    tt_policy = PI05Policy.from_pretrained(PI05_RTC_CKPT).to("cpu").eval()
    tt_policy.config.rtc_config = copy.deepcopy(rtc_cfg)
    tt_policy.init_rtc_processor()
    attach_tt_inference(tt_policy)

    with torch.no_grad():
        # Warmup
        _ = tt_policy.predict_action_chunk(copy.deepcopy(proc_obs), noise=fixed_noise.clone())
        t0 = time.perf_counter()
        tt_plain = tt_policy.predict_action_chunk(copy.deepcopy(proc_obs), noise=fixed_noise.clone()).numpy()
        plain_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        tt_rtc = tt_policy.predict_action_chunk(
            copy.deepcopy(proc_obs),
            noise=fixed_noise.clone(),
            inference_delay=4,
            prev_chunk_left_over=prev_leftover.clone(),
            execution_horizon=12,
        ).numpy()
        rtc_ms = (time.perf_counter() - t1) * 1000.0

    plain_pcc = pcc(tt_plain, pt_plain)
    rtc_pcc = pcc(tt_rtc, pt_rtc)
    print(
        f"\n[π0.5 3.3B BH inference] chunk_pcc={plain_pcc:.6f} ({plain_ms:.1f}ms) | "
        f"rtc_trained(delay=4)_pcc={rtc_pcc:.6f} ({rtc_ms:.1f}ms)"
    )
    assert plain_pcc > 0.995, f"π0.5 chunk PCC too low: {plain_pcc}"
    assert rtc_pcc > 0.995, f"π0.5 rtc_trained PCC too low: {rtc_pcc}"

    # --- Part B: Live Zenoh PolicyServer serving BOTH chunk & rtc_trained <-> Unmodified RemoteClient ---
    import json

    ckpt_cfg_json = json.loads((PI05_RTC_CKPT / "config.json").read_text())
    in_feats = ckpt_cfg_json["input_features"]
    state_dim = int(in_feats["observation.state"]["shape"][0])
    state_names = tuple(f"state_{i}" for i in range(state_dim))
    server_features = [
        FeatureSpec(
            name="observation.state",
            shape=(state_dim,),
            dtype="float32",
            names=state_names,
            semantics="so101-state-v1",
        )
    ]
    cam_keys = [k for k, v in in_feats.items() if v["type"] == "VISUAL"]
    for ck in cam_keys:
        _, h, w = in_feats[ck]["shape"]
        server_features.append(
            FeatureSpec(
                name=ck,
                shape=(int(h), int(w), 3),
                dtype="uint8",
                kind="rgb",
                semantics=f"rgb-{ck.split('.')[-1]}-v1",
            )
        )

    port = _free_tcp_port()
    endpoint = f"tcp/127.0.0.1:{port}"
    server_cfg = ServerConfig(
        deployment="pi05-so101-bh-rtc",
        model=ModelConfig(repo_or_path=str(PI05_RTC_CKPT), device="cpu"),
        execution=ExecutionConfig(
            supported_modes=["chunk", "rtc_trained"],
            action_fps=30.0,
            rtc=RTCConfig(enabled=True, mode="trained", execution_horizon=12),
            action_deadline_s=15.0,
            warmup_calls=2,
        ),
        zenoh=ZenohConfig(mode="peer", listen_endpoints=[endpoint], connect_endpoints=[]),
        semantics="so101-degrees-v1",
        robot_type="so101_follower",
        features=server_features,
        action_feature=FeatureSpec(
            name="action",
            shape=(6,),
            dtype="float32",
            names=SO101_JOINTS,
            semantics="so101-degrees-v1",
        ),
    )

    runner, identity = load_tt_deployment(server_cfg)
    worker = SessionWorker(
        runner,
        deployment=server_cfg.deployment,
        artifact_identity=identity,
        semantics=server_cfg.semantics,
        action_deadline_s=15.0,
    )
    server = PolicyServer(worker, ZenohTransport(server_cfg.zenoh))
    srv_thread = threading.Thread(target=server.serve, daemon=True)
    srv_thread.start()
    time.sleep(0.5)

    try:
        client_cfg = RemoteInferenceConfig(
            endpoint=endpoint,
            deployment="pi05-so101-bh-rtc",
            semantics="so101-degrees-v1",
            mode=ExecutionMode.RTC_TRAINED,
            action_timeout_s=15.0,
            startup_timeout_s=20.0,
        )
        client = RemoteClient.connect(client_cfg)
        caps = client.capabilities
        assert ExecutionMode.RTC_TRAINED in caps.modes
        assert caps.training_max_delay == 8

        client.admit(
            features=caps.features,
            action_feature=caps.action_feature,
            semantics=client_cfg.semantics,
            action_interval=caps.action_interval,
            mode=ExecutionMode.RTC_TRAINED,
        )
        engine = RemoteInferenceEngine(client, client_cfg, task="Pick up the lego block")
        interpolator = ActionInterpolator(multiplier=1)
        sent_actions = []

        engine.start()
        engine.resume()
        try:
            obs = {"observation.state": rng.standard_normal((state_dim,)).astype(np.float32) * 10.0}
            for ck in cam_keys:
                _, h, w = in_feats[ck]["shape"]
                obs[ck] = rng.integers(0, 255, size=(int(h), int(w), 3), dtype=np.uint8)
            deadline = time.monotonic() + 25.0
            while len(sent_actions) < 20 and time.monotonic() < deadline:
                engine.submit_observation(obs, capture_time=time.monotonic())
                dispatch_tick(
                    engine,
                    interpolator,
                    send=lambda act: sent_actions.append(act.detach().cpu().numpy().copy()),
                    hold=lambda: None,
                )
                time.sleep(1.0 / 30.0)
        finally:
            engine.stop()

        print(
            f"[π0.5 Zenoh Live RTC_TRAINED] sent_actions={len(sent_actions)} "
            f"training_max_delay={caps.training_max_delay} first_action={sent_actions[0].round(3).tolist()}"
        )
        assert len(sent_actions) >= 20, f"Expected >= 20 RTC_TRAINED actions over Zenoh, got {len(sent_actions)}"
        assert all(np.isfinite(a).all() for a in sent_actions)
    finally:
        server.stop(reason="test complete")
        srv_thread.join(timeout=5.0)
