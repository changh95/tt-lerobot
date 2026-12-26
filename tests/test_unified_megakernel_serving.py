"""Live Blackhole Integration Suite: Unified 14-Policy Persistent Megakernel Serving & Eval Stack.

Verifies live on a single Blackhole chip (pass ``TT_VISIBLE_DEVICES=<id>`` + single-chip MGD):
  1. ``smolvla`` (``lerobot/smolvla_libero``):
     - Direct ``attach_tt_inference(policy, engine="megakernel")`` parity vs PyTorch FP32 & ~11-14 ms latency
     - Live ``tt-lerobot-eval --policy.path=lerobot/smolvla_libero --env.type=libero --env.task=libero_spatial
       --env.task_ids=[0] --eval.n_episodes=1 --engine=megakernel`` (Task 0 success=1!)
  2. ``pi0`` (``lerobot/pi0_libero_finetuned_v044``):
     - Direct ``attach_tt_inference(policy, engine="megakernel")`` parity vs PyTorch FP32 & ~28 ms latency
  3. ``g05`` (``lerobot/g05_libero``, megakernel-only):
     - ``load_megakernel_policy("g05", ...)`` + live MuJoCo ``libero_spatial`` Task 0 episode (success=1, ~27 ms!)
     - Live ``tt-lerobot-eval --policy.path=lerobot/g05_libero --env.type=libero --env.task=libero_spatial
       --env.task_ids=[0] --eval.n_episodes=1 --engine=megakernel`` (Task 0 success=1!)
  4. ``lawam`` (``jialei02/lawam-libero-sft-lerobot``, megakernel-only):
     - ``load_megakernel_policy("lawam", ...)`` + live MuJoCo ``libero_spatial`` Task 0 episode (success=1, ~17 ms!)
  5. Zenoh ``PolicyRunner`` / ``load_tt_deployment(..., engine="megakernel")`` on ``smolvla``!

Each test executes in an isolated subprocess so UMD cleanly acquires and releases the Blackhole
chip between models with zero ``CHIP_IN_USE`` contention or residual host/device allocations.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_py_isolated(code: str, *, timeout: int = 360) -> Dict[str, Any]:
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("PI05_DISPATCH", "tensix")
    env.setdefault("TT_MK_DISPATCH", "tensix")
    env.setdefault("TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES", "0")
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Isolated Blackhole subprocess failed (rc={proc.returncode}):\n"
            f"--- STDOUT ---\n{proc.stdout[-3000:]}\n"
            f"--- STDERR ---\n{proc.stderr[-3000:]}"
        )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:") :])
    raise AssertionError(
        f"No RESULT_JSON marker found in subprocess output:\n"
        f"--- STDOUT ---\n{proc.stdout[-3000:]}\n"
        f"--- STDERR ---\n{proc.stderr[-3000:]}"
    )


def _record_result(key: str, payload: Dict[str, Any]) -> None:
    out_file = os.environ.get("TRACK1B_RESULTS_JSON")
    if not out_file:
        return
    p = Path(out_file)
    p.parent.mkdir(parents=True, exist_ok=True)
    data: Dict[str, Any] = {}
    if p.is_file():
        try:
            data = json.loads(p.read_text())
        except Exception:
            data = {}
    data[key] = payload
    p.write_text(json.dumps(data, indent=2))


@pytest.mark.tt
def test_1_smolvla_attach_megakernel_parity_and_speed():
    code = """
    import copy, json, time
    import numpy as np
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from tt_lerobot.serve import attach_tt_inference

    repo = "lerobot/smolvla_libero"
    pt_policy = SmolVLAPolicy.from_pretrained(repo).to("cpu").eval()
    pre, post = make_pre_post_processors(
        policy_cfg=pt_policy.config,
        pretrained_path=repo,
        preprocessor_overrides={"device_processor": {"device": "cpu"}},
    )

    rng = np.random.default_rng(42)
    raw_obs = {
        "observation.images.image": torch.from_numpy(rng.uniform(0, 1, (1, 3, 256, 256)).astype(np.float32)),
        "observation.images.image2": torch.from_numpy(rng.uniform(0, 1, (1, 3, 256, 256)).astype(np.float32)),
        "observation.state": torch.zeros((1, 8), dtype=torch.float32),
        "task": ["pick up the black bowl between the plate and the ramekin and place it on the plate"],
    }
    proc_obs = pre(copy.deepcopy(raw_obs))
    fixed_noise = torch.from_numpy(rng.standard_normal((1, 50, 32)).astype(np.float32))

    with torch.no_grad():
        pt_chunk = pt_policy.predict_action_chunk(copy.deepcopy(proc_obs), noise=fixed_noise.clone()).numpy()

    adapter = attach_tt_inference(pt_policy, engine="megakernel")
    try:
        # Warmup + parity check
        with torch.no_grad():
            tt_chunk = pt_policy.predict_action_chunk(copy.deepcopy(proc_obs), noise=fixed_noise.clone()).numpy()

        dev_ms = []
        tot_ms = []
        for _ in range(10):
            with torch.no_grad():
                _ = pt_policy.predict_action_chunk(copy.deepcopy(proc_obs), noise=fixed_noise.clone())
            dev_ms.append(float(adapter.last_timing_ms["device_ms"]))
            tot_ms.append(float(adapter.last_timing_ms["total_ms"]))

        # Also exercise select_action queue + reset
        pt_policy.reset()
        a0 = pt_policy.select_action(copy.deepcopy(proc_obs), noise=fixed_noise.clone())
        a1 = pt_policy.select_action(copy.deepcopy(proc_obs), noise=fixed_noise.clone())
        unnorm_a0 = post(a0).numpy()

        af = pt_chunk.reshape(-1).astype(np.float64)
        bf = tt_chunk.reshape(-1).astype(np.float64)
        pcc = float(np.corrcoef(af, bf)[0, 1])
        mae = float(np.abs(af - bf).mean())
        res = {
            "policy": "smolvla",
            "weights_repo": repo,
            "shape": list(tt_chunk.shape),
            "pcc": round(pcc, 6),
            "mae": round(mae, 6),
            "device_ms_median": round(float(np.median(dev_ms)), 2),
            "total_ms_median": round(float(np.median(tot_ms)), 2),
            "select_action_shape": list(unnorm_a0.shape),
            "kernel_digest": adapter.kernel_digest,
            "finite": bool(np.isfinite(tt_chunk).all() and np.isfinite(unnorm_a0).all()),
        }
        print("RESULT_JSON:" + json.dumps(res), flush=True)
    finally:
        adapter.close()
    """
    res = _run_py_isolated(code)
    print(f"\n[smolvla attach_tt_inference megakernel] {res}")
    _record_result("smolvla_attach_megakernel", res)
    assert res["finite"] is True
    assert res["shape"] == [1, 50, 7]
    assert res["pcc"] >= 0.99, f"Expected SmolVLA megakernel PCC >= 0.99, got {res['pcc']}"
    assert res["device_ms_median"] < 20.0, f"Expected SmolVLA device_ms < 20 ms, got {res['device_ms_median']}"


@pytest.mark.tt
def test_2_smolvla_tt_lerobot_eval_libero_task0(tmp_path: Path):
    out_dir = tmp_path / "smolvla_eval_t0"
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("PI05_DISPATCH", "tensix")
    env.setdefault("TT_MK_DISPATCH", "tensix")
    env.setdefault("TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES", "0")
    eval_bin = str(Path(sys.executable).parent / "tt-lerobot-eval")
    cmd = [
        eval_bin,
        "--policy.path=lerobot/smolvla_libero",
        "--env.type=libero",
        "--env.task=libero_spatial",
        "--env.task_ids=[0]",
        "--eval.n_episodes=1",
        "--eval.batch_size=1",
        "--seed=1000",
        f"--output_dir={out_dir}",
        "--engine=megakernel",
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=360)
    if proc.returncode != 0:
        raise AssertionError(
            f"tt-lerobot-eval failed for smolvla (rc={proc.returncode}):\n"
            f"--- STDOUT ---\n{proc.stdout[-3000:]}\n"
            f"--- STDERR ---\n{proc.stderr[-3000:]}"
        )
    info = json.loads((out_dir / "eval_info.json").read_text())
    res = {
        "policy": "smolvla",
        "cli": "tt-lerobot-eval",
        "engine": info["tt_engine"],
        "n_success": info["overall"]["n_success"],
        "n_episodes": info["overall"]["n_episodes"],
        "pc_success": info["overall"]["pc_success"],
        "wall_s": round(float(info["tt_wall_s"]), 2),
        "last_timing_ms": info.get("tt_last_timing_ms", {}),
    }
    print(f"\n[smolvla tt-lerobot-eval libero_spatial T0] {res}")
    _record_result("smolvla_tt_lerobot_eval_libero_t0", res)
    assert res["engine"] == "megakernel"
    assert res["n_success"] == 1 and res["n_episodes"] == 1
    if "device_ms" in res["last_timing_ms"]:
        assert res["last_timing_ms"]["device_ms"] < 20.0


@pytest.mark.tt
def test_3_pi0_attach_megakernel_parity_and_speed():
    code = """
    import copy, json
    import numpy as np
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi0.modeling_pi0 import PI0Policy
    from tt_lerobot.serve import attach_tt_inference

    repo = "lerobot/pi0_libero_finetuned_v044"
    pt_policy = PI0Policy.from_pretrained(repo).to("cpu").eval()
    pre, post = make_pre_post_processors(
        policy_cfg=pt_policy.config,
        pretrained_path=repo,
        preprocessor_overrides={"device_processor": {"device": "cpu"}},
    )

    rng = np.random.default_rng(123)
    raw_obs = {
        "observation.images.image": torch.from_numpy(rng.uniform(0, 1, (1, 3, 256, 256)).astype(np.float32)),
        "observation.images.image2": torch.from_numpy(rng.uniform(0, 1, (1, 3, 256, 256)).astype(np.float32)),
        "observation.state": torch.zeros((1, 8), dtype=torch.float32),
        "task": ["pick up the black bowl between the plate and the ramekin and place it on the plate"],
    }
    proc_obs = pre(copy.deepcopy(raw_obs))
    fixed_noise = torch.from_numpy(rng.standard_normal((1, 50, 32)).astype(np.float32))

    with torch.no_grad():
        pt_chunk = pt_policy.predict_action_chunk(copy.deepcopy(proc_obs), noise=fixed_noise.clone()).numpy()

    adapter = attach_tt_inference(pt_policy, engine="megakernel", prompt_buckets=(32, 64))
    try:
        with torch.no_grad():
            tt_chunk = pt_policy.predict_action_chunk(copy.deepcopy(proc_obs), noise=fixed_noise.clone()).numpy()

        dev_ms = []
        tot_ms = []
        for _ in range(10):
            with torch.no_grad():
                _ = pt_policy.predict_action_chunk(copy.deepcopy(proc_obs), noise=fixed_noise.clone())
            dev_ms.append(float(adapter.last_timing_ms["device_ms"]))
            tot_ms.append(float(adapter.last_timing_ms["total_ms"]))

        af = pt_chunk.reshape(-1).astype(np.float64)
        bf = tt_chunk.reshape(-1).astype(np.float64)
        pcc = float(np.corrcoef(af, bf)[0, 1])
        mae = float(np.abs(af - bf).mean())
        res = {
            "policy": "pi0",
            "weights_repo": repo,
            "shape": list(tt_chunk.shape),
            "pcc": round(pcc, 6),
            "mae": round(mae, 6),
            "device_ms_median": round(float(np.median(dev_ms)), 2),
            "total_ms_median": round(float(np.median(tot_ms)), 2),
            "kernel_digest": adapter.kernel_digest,
            "finite": bool(np.isfinite(tt_chunk).all()),
        }
        print("RESULT_JSON:" + json.dumps(res), flush=True)
    finally:
        adapter.close()
    """
    res = _run_py_isolated(code, timeout=420)
    print(f"\n[pi0 attach_tt_inference megakernel] {res}")
    _record_result("pi0_attach_megakernel", res)
    assert res["finite"] is True
    assert res["shape"] == [1, 50, 7]
    assert res["pcc"] >= 0.99, f"Expected PI0 megakernel PCC >= 0.99, got {res['pcc']}"
    assert res["device_ms_median"] < 40.0, f"Expected PI0 device_ms < 40 ms, got {res['device_ms_median']}"


@pytest.mark.tt
def test_4_g05_load_megakernel_policy_and_libero_task0():
    code = """
    import json, os
    import numpy as np
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle
    from tt_lerobot.serve import load_megakernel_policy

    repo = "lerobot/g05_libero"
    policy = load_megakernel_policy("g05", repo, device_id=0, dispatch="tensix", prompt_buckets=(64, 96))
    try:
        suite = benchmark.get_benchmark_dict()["libero_spatial"]()
        task = suite.get_task(0)
        bddl_path = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        init_states = suite.get_task_init_states(0)
        instruction = str(task.language)

        env = OffScreenRenderEnv(bddl_file_name=bddl_path, camera_heights=256, camera_widths=256)
        try:
            policy.reset()
            env.seed(1000)
            env.reset()
            obs = env.set_init_state(init_states[0])
            for _ in range(10):
                obs, _, _, _ = env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64))

            dev_ms = []
            tot_ms = []
            success = False
            steps = 0
            while steps < 220:
                agent_rgb = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wrist_rgb = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                state = np.concatenate([
                    np.asarray(obs["robot0_eef_pos"], dtype=np.float32),
                    np.asarray(quat2axisangle(obs["robot0_eef_quat"]), dtype=np.float32),
                    np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32),
                ]).astype(np.float32)

                was_empty = len(policy._action_queue) == 0
                act_t = policy.select_action({
                    "observation.images.image": agent_rgb,
                    "observation.images.image2": wrist_rgb,
                    "observation.state": state,
                    "task": [instruction],
                })
                if was_empty and policy.last_timing_ms:
                    dev_ms.append(float(policy.last_timing_ms["device_ms"]))
                    tot_ms.append(float(policy.last_timing_ms["total_ms"]))

                obs, reward, done, _ = env.step(act_t[0].numpy().astype(np.float64))
                steps += 1
                if bool(done) or float(reward) >= 1.0:
                    success = True
                    break
        finally:
            env.close()

        res = {
            "policy": "g05",
            "weights_repo": repo,
            "suite": "libero_spatial",
            "task_id": 0,
            "success": bool(success),
            "steps": int(steps),
            "n_chunks": len(dev_ms),
            "device_ms_median": round(float(np.median(dev_ms)), 2),
            "total_ms_median": round(float(np.median(tot_ms)), 2),
            "kernel_digest": policy.kernel_digest,
        }
        print("RESULT_JSON:" + json.dumps(res), flush=True)
    finally:
        policy.close()
    """
    res = _run_py_isolated(code, timeout=420)
    print(f"\n[g05 load_megakernel_policy libero_spatial T0] {res}")
    _record_result("g05_load_megakernel_policy_libero_t0", res)
    assert res["success"] is True, f"Expected g05 Task 0 success=True, got {res}"
    assert res["device_ms_median"] < 40.0, f"Expected g05 device_ms < 40 ms, got {res['device_ms_median']}"


@pytest.mark.tt
def test_5_lawam_load_megakernel_policy_and_libero_task0():
    code = """
    import json, os
    import numpy as np
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from tt_lerobot.serve import load_megakernel_policy

    repo = "jialei02/lawam-libero-sft-lerobot"
    policy = load_megakernel_policy("lawam", repo, device_id=0, dispatch="tensix")
    try:
        suite = benchmark.get_benchmark_dict()["libero_spatial"]()
        task = suite.get_task(0)
        bddl_path = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        init_states = suite.get_task_init_states(0)
        instruction = str(task.language)

        env = OffScreenRenderEnv(bddl_file_name=bddl_path, camera_heights=256, camera_widths=256)
        try:
            policy.reset()
            env.seed(1000)
            env.reset()
            obs = env.set_init_state(init_states[0])
            for _ in range(10):
                obs, _, _, _ = env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64))

            dev_ms = []
            tot_ms = []
            success = False
            steps = 0
            while steps < 280:
                agent_rgb = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wrist_rgb = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])

                was_empty = len(policy._action_queue) == 0
                act_t = policy.select_action({
                    "observation.images.image": agent_rgb,
                    "observation.images.image2": wrist_rgb,
                    "task": [instruction],
                })
                if was_empty and policy.last_timing_ms:
                    dev_ms.append(float(policy.last_timing_ms["device_ms"]))
                    tot_ms.append(float(policy.last_timing_ms["total_ms"]))

                obs, reward, done, _ = env.step(act_t[0].numpy().astype(np.float64))
                steps += 1
                if bool(done) or float(reward) >= 1.0:
                    success = True
                    break
        finally:
            env.close()

        res = {
            "policy": "lawam",
            "weights_repo": repo,
            "suite": "libero_spatial",
            "task_id": 0,
            "success": bool(success),
            "steps": int(steps),
            "n_chunks": len(dev_ms),
            "device_ms_median": round(float(np.median(dev_ms)), 2),
            "total_ms_median": round(float(np.median(tot_ms)), 2),
            "kernel_digest": policy.kernel_digest,
        }
        print("RESULT_JSON:" + json.dumps(res), flush=True)
    finally:
        policy.close()
    """
    res = _run_py_isolated(code, timeout=420)
    print(f"\n[lawam load_megakernel_policy libero_spatial T0] {res}")
    _record_result("lawam_load_megakernel_policy_libero_t0", res)
    assert res["success"] is True, f"Expected lawam Task 0 success=True, got {res}"
    assert res["device_ms_median"] < 30.0, f"Expected lawam device_ms < 30 ms, got {res['device_ms_median']}"


@pytest.mark.tt
def test_6_smolvla_policy_runner_zenoh_deployment_megakernel():
    code = """
    import json
    import numpy as np
    from lerobot.inference import ExecutionMode, FeatureSpec, ObservationSnapshot
    from lerobot.remote_inference import ExecutionConfig, ModelConfig, ServerConfig
    from lerobot.transport import ZenohConfig
    from tt_lerobot.serve.policy_server import load_tt_deployment

    cfg = ServerConfig(
        deployment="smolvla-libero-mk-test",
        robot_type="panda",
        semantics="libero-delta-v1",
        model=ModelConfig(repo_or_path="lerobot/smolvla_libero", device="cpu"),
        execution=ExecutionConfig(
            supported_modes=[ExecutionMode.CHUNK],
            action_fps=20.0,
            action_deadline_s=5.0,
            idle_timeout_s=15.0,
            warmup_calls=2,
            n_action_steps=10,
        ),
        zenoh=ZenohConfig(mode="peer", listen_endpoints=["tcp/127.0.0.1:7499"], connect_endpoints=[]),
        features=[
            FeatureSpec(name="observation.state", shape=(8,), dtype="float32", kind="tensor", semantics="libero-delta-v1"),
            FeatureSpec(name="observation.images.camera1", shape=(256, 256, 3), dtype="uint8", kind="rgb", semantics="libero-delta-v1"),
            FeatureSpec(name="observation.images.camera2", shape=(256, 256, 3), dtype="uint8", kind="rgb", semantics="libero-delta-v1"),
        ],
        action_feature=FeatureSpec(name="action", shape=(7,), dtype="float32", kind="tensor", semantics="libero-delta-v1"),
    )

    runner, identity = load_tt_deployment(cfg, engine="megakernel")
    try:
        rng = np.random.default_rng(9)
        snap = ObservationSnapshot(
            {
                "observation.state": np.zeros((8,), dtype=np.float32),
                "observation.images.camera1": rng.integers(0, 255, (256, 256, 3), dtype=np.uint8),
                "observation.images.camera2": rng.integers(0, 255, (256, 256, 3), dtype=np.uint8),
            },
            0.0,
            "pick up the black bowl between the plate and the ramekin and place it on the plate",
            observation_id="obs-1",
        )
        policy_ms = []
        dev_ms = []
        chunk = None
        eng = runner.policy._tt_inference_engine
        for _ in range(5):
            chunk = runner.predict(snap, mode=ExecutionMode.CHUNK)
            policy_ms.append(float(chunk.server_durations["policy"]) * 1e3)
            dev_ms.append(float(eng.last_timing_ms["device_ms"]))

        acts = chunk.canonical_actions.numpy()
        res = {
            "policy": "smolvla",
            "deployment": cfg.deployment,
            "identity_prefix": identity[:16],
            "execution_steps": int(chunk.execution_steps),
            "canonical_shape": list(acts.shape),
            "finite": bool(np.isfinite(acts).all()),
            "device_ms_median": round(float(np.median(dev_ms)), 2),
            "runner_policy_ms_median": round(float(np.median(policy_ms)), 2),
            "kernel_digest": eng.kernel_digest,
        }
        print("RESULT_JSON:" + json.dumps(res), flush=True)
    finally:
        eng = getattr(runner.policy, "_tt_inference_engine", None)
        if eng is not None and hasattr(eng, "close"):
            eng.close()
    """
    res = _run_py_isolated(code, timeout=360)
    print(f"\n[smolvla PolicyRunner load_tt_deployment megakernel] {res}")
    _record_result("smolvla_policy_runner_megakernel", res)
    assert res["finite"] is True
    assert res["canonical_shape"] == [10, 7]
    assert res["execution_steps"] == 10
    assert res["device_ms_median"] < 20.0


@pytest.mark.tt
def test_7_g05_tt_lerobot_eval_libero_task0(tmp_path: Path):
    out_dir = tmp_path / "g05_eval_t0"
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("PI05_DISPATCH", "tensix")
    env.setdefault("TT_MK_DISPATCH", "tensix")
    env.setdefault("TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES", "0")
    eval_bin = str(Path(sys.executable).parent / "tt-lerobot-eval")
    cmd = [
        eval_bin,
        "--policy.path=lerobot/g05_libero",
        "--env.type=libero",
        "--env.task=libero_spatial",
        "--env.task_ids=[0]",
        "--eval.n_episodes=1",
        "--eval.batch_size=1",
        "--seed=1000",
        f"--output_dir={out_dir}",
        "--engine=megakernel",
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=420)
    if proc.returncode != 0:
        raise AssertionError(
            f"tt-lerobot-eval failed for g05 (rc={proc.returncode}):\n"
            f"--- STDOUT ---\n{proc.stdout[-3000:]}\n"
            f"--- STDERR ---\n{proc.stderr[-3000:]}"
        )
    info = json.loads((out_dir / "eval_info.json").read_text())
    res = {
        "policy": "g05",
        "cli": "tt-lerobot-eval",
        "engine": info["tt_engine"],
        "n_success": info["overall"]["n_success"],
        "n_episodes": info["overall"]["n_episodes"],
        "pc_success": info["overall"]["pc_success"],
        "wall_s": round(float(info["tt_wall_s"]), 2),
        "last_timing_ms": info.get("tt_last_timing_ms", {}),
    }
    print(f"\n[g05 tt-lerobot-eval libero_spatial T0] {res}")
    _record_result("g05_tt_lerobot_eval_libero_t0", res)
    assert res["engine"] == "megakernel"
    assert res["n_success"] == 1 and res["n_episodes"] == 1
    if "device_ms" in res["last_timing_ms"]:
        assert res["last_timing_ms"]["device_ms"] < 40.0

