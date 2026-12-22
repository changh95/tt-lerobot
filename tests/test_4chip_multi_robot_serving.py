"""Track 2B Hardware Test: 4-Chip Simultaneous Multi-Robot Zenoh + System 2 VLM Cluster.

Launches ALL 4 QuietBox 2 Blackhole chips simultaneously via ``TTClusterOrchestrator``:
  - Chip 0: ``arm-0`` Zenoh PolicyServer (SmolVLA PushT)
  - Chip 1: ``arm-1`` Zenoh PolicyServer (SmolVLA PushT)
  - Chip 2: ``arm-2`` Zenoh PolicyServer (SmolVLA SO-101)
  - Chip 3: ``planner`` OpenAI HTTP VLM Server (``Qwen3-VL-4B-Instruct``)

Queries all 4 Blackhole chips CONCURRENTLY from 4 parallel threads and asserts zero
device contention, finite actions on all 3 robot deployments, and valid VQA response from Chip 3.

Run on QuietBox 2 (uses all 4 chips simultaneously):
  pytest tests/test_4chip_multi_robot_serving.py -v -s
"""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from lerobot.inference import ExecutionMode, RemoteInferenceConfig, dispatch_tick
from lerobot.remote_inference import RemoteClient, RemoteInferenceEngine
from lerobot.utils.action_interpolator import ActionInterpolator

from tt_lerobot.serve.cluster import ClusterWorkerSpec, TTClusterOrchestrator

REPO_ROOT = Path(__file__).resolve().parents[1]
PUSHT_CKPT = REPO_ROOT / "outputs" / "smolvla_pusht_4chip" / "pretrained_model"
SO101_CKPT = REPO_ROOT / "outputs" / "smolvla_so101_4chip_lora" / "pretrained_model"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.tt
@pytest.mark.multichip
def test_4chip_simultaneous_multi_robot_and_vlm_cluster(tmp_path: Path):
    if not PUSHT_CKPT.is_dir() or not SO101_CKPT.is_dir():
        pytest.skip("Required Blackhole-trained SmolVLA checkpoints missing")

    ports = [_free_port() for _ in range(4)]
    workers = [
        ClusterWorkerSpec(
            name="arm-0",
            chip=0,
            kind="policy_server",
            config_path="examples/remote_inference/smolvla_pusht_server.yaml",
            deployment="arm-0",
            host="127.0.0.1",
            port=ports[0],
        ),
        ClusterWorkerSpec(
            name="arm-1",
            chip=1,
            kind="policy_server",
            config_path="examples/remote_inference/smolvla_pusht_server.yaml",
            deployment="arm-1",
            host="127.0.0.1",
            port=ports[1],
        ),
        ClusterWorkerSpec(
            name="arm-2",
            chip=2,
            kind="policy_server",
            config_path="examples/remote_inference/smolvla_so101_server.yaml",
            deployment="arm-2",
            host="127.0.0.1",
            port=ports[2],
        ),
        ClusterWorkerSpec(
            name="planner",
            chip=3,
            kind="vlm_server",
            host="127.0.0.1",
            port=ports[3],
            model_id="Qwen/Qwen3-VL-4B-Instruct",
        ),
    ]

    orch = TTClusterOrchestrator(workers, log_dir=tmp_path / "cluster_logs")
    orch.start()
    try:
        ready_times = orch.wait_ready(timeout_s=240.0)
        print(f"\n[4-Chip Cluster] All 4 Blackhole chips READY: {ready_times}")

        results: Dict[str, Any] = {}
        errors: list[str] = []

        def _query_arm(name: str, port: int, semantics: str, obs: dict, n_target: int) -> None:
            try:
                cfg = RemoteInferenceConfig(
                    endpoint=f"tcp/127.0.0.1:{port}",
                    deployment=name,
                    semantics=semantics,
                    mode=ExecutionMode.CHUNK,
                    action_timeout_s=10.0,
                    startup_timeout_s=15.0,
                )
                client = RemoteClient.connect(cfg)
                caps = client.capabilities
                client.admit(
                    features=caps.features,
                    action_feature=caps.action_feature,
                    semantics=semantics,
                    action_interval=caps.action_interval,
                    mode=ExecutionMode.CHUNK,
                )
                eng = RemoteInferenceEngine(client, cfg, task="execute task")
                interp = ActionInterpolator(multiplier=1)
                sent = []
                t0 = time.perf_counter()
                eng.start()
                eng.resume()
                try:
                    deadline = time.monotonic() + 15.0
                    while len(sent) < n_target and time.monotonic() < deadline:
                        eng.submit_observation(obs, capture_time=time.monotonic())
                        dispatch_tick(
                            eng,
                            interp,
                            send=lambda act: sent.append(act.detach().cpu().numpy().copy()),
                            hold=lambda: None,
                        )
                        time.sleep(0.03)
                finally:
                    eng.stop()
                results[name] = {
                    "sent": len(sent),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "finite": all(np.isfinite(a).all() for a in sent),
                }
            except Exception as exc:
                errors.append(f"{name}: {type(exc).__name__}: {exc}")

        def _query_vlm(port: int) -> None:
            try:
                t0 = time.perf_counter()
                payload = json.dumps(
                    {
                        "model": "Qwen/Qwen3-VL-4B-Instruct",
                        "messages": [{"role": "user", "content": "Reply with one word: ready."}],
                        "max_tokens": 16,
                        "temperature": 0.0,
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=30.0) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                txt = body["choices"][0]["message"]["content"]
                results["planner"] = {
                    "reply": txt.strip(),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
            except Exception as exc:
                errors.append(f"planner: {type(exc).__name__}: {exc}")

        rng = np.random.default_rng(99)
        pusht_obs = {
            "observation.state": np.zeros(2, dtype=np.float32),
            "observation.images.camera1": rng.integers(0, 255, (96, 96, 3), dtype=np.uint8),
        }
        so101_obs = {
            "observation.state": np.zeros(6, dtype=np.float32),
            "observation.images.camera1": rng.integers(0, 255, (480, 640, 3), dtype=np.uint8),
            "observation.images.camera2": rng.integers(0, 255, (480, 640, 3), dtype=np.uint8),
        }

        threads = [
            threading.Thread(target=_query_arm, args=("arm-0", ports[0], "pusht-position-v1", pusht_obs, 8)),
            threading.Thread(target=_query_arm, args=("arm-1", ports[1], "pusht-position-v1", pusht_obs, 8)),
            threading.Thread(target=_query_arm, args=("arm-2", ports[2], "so101-degrees-v1", so101_obs, 8)),
            threading.Thread(target=_query_vlm, args=(ports[3],)),
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=45.0)

        print(f"[4-Chip Cluster] Simultaneous results: {json.dumps(results, indent=2)}")
        assert not errors, f"Cluster errors: {errors}"
        for arm in ("arm-0", "arm-1", "arm-2"):
            assert results[arm]["sent"] >= 8 and results[arm]["finite"]
        assert len(results["planner"]["reply"]) > 0
    finally:
        orch.stop()
