"""Track 5B Hardware Parity & E2E Test: ``TDMPCPolicy`` on Tenstorrent Blackhole ``ttml``.

Covers:
  - Pure-CPU zero-UMD unit tests (included in ``pytest -m "not tt"``):
      * ``"tdmpc"`` registered in ``SUPPORTED_TT_POLICIES`` & ``_compute_delta_timestamps``
      * ``resolve_effective_engine("tdmpc", "auto") == "ttml"``
  - Blackhole ``@pytest.mark.tt`` hardware tests:
      1. Forward parity (``encode``, ``dynamics``, ``reward``, ``pi``, ``V``, ``Qs`` PCC >= 0.9999),
         full horizon-5 TOLD loss parity (rel_err < 1%), per-parameter backward gradient parity
         (PCC >= 0.995 across encoder, dynamics, reward, Q-ensemble, V, pi, and host image Conv2d),
         bidirectional LeRobot checkpoint round-trip (max_diff < 1e-6), and EMA target parity for
         BOTH keypoint+state (``pusht_keypoints``) and image+state (``pusht``) configs.
      2. Vectorized CEM/MPPI planning inference parity (``TTTDMPCInferenceEngine`` / ``attach_tt_inference``
         vs PyTorch FP32 ``TDMPCPolicy.plan`` & ``estimate_value`` with N=563, 6 iters, H=5).
      3. End-to-end ``tt-lerobot-train --policy.type=tdmpc`` on ``lerobot/pusht_keypoints``,
         checkpoint export -> reload in unmodified ``TDMPCPolicy`` -> ``attach_tt_inference``
         -> closed-loop ``gym_pusht/PushT-v0`` evaluation.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _tt_subproc_cmd(inner_cmd: str) -> list[str]:
    """Run hardware subprocess respecting pre-configured Chip isolation env vars if present."""
    if os.environ.get("TT_VISIBLE_DEVICES"):
        return ["bash", "-lc", f"source {REPO_ROOT}/.venv/bin/activate && {inner_cmd}"]
    chip = os.environ.get("TT_TEST_CHIP", "0")
    return [
        "bash",
        "-lc",
        f"source {REPO_ROOT}/scripts/tt_env.sh 1chip {chip} && source {REPO_ROOT}/.venv/bin/activate && {inner_cmd}",
    ]


def _run_py(code: str, timeout: int = 240) -> dict:
    proc = subprocess.run(
        _tt_subproc_cmd("SDL_VIDEODRIVER=dummy MUJOCO_GL=egl python -"),
        input=code,
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Subprocess failed rc={proc.returncode}:\nSTDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}"
        )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:") :])
    raise AssertionError(f"Missing RESULT_JSON:\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}")


# ---------------------------------------------------------------------------
# Pure-CPU zero-UMD unit test (runs under `pytest -m "not tt"`)
# ---------------------------------------------------------------------------


def test_tdmpc_cpu_wiring_and_zero_umd() -> None:
    from tt_lerobot.serve.tt_pi05_adapter import resolve_effective_engine
    from tt_lerobot.train.unified_train import SUPPORTED_TT_POLICIES, _compute_delta_timestamps

    assert "tdmpc" in SUPPORTED_TT_POLICIES
    assert resolve_effective_engine("tdmpc", "auto") == "ttml"
    assert resolve_effective_engine("tdmpc", "ttml") == "ttml"
    with pytest.raises(ValueError, match="engine='megakernel' supports"):
        resolve_effective_engine("tdmpc", "megakernel")

    fake_policy_cfg = SimpleNamespace(
        type="tdmpc",
        horizon=5,
        input_features={"observation.state": object(), "observation.environment_state": object()},
    )
    fake_meta = SimpleNamespace(
        fps=10.0,
        features={
            "observation.state": {},
            "observation.environment_state": {},
            "action": {},
            "next.reward": {},
        },
    )
    dt = _compute_delta_timestamps(fake_policy_cfg, fake_meta, {})
    assert dt["observation.state"] == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    assert dt["observation.environment_state"] == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    assert dt["action"] == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4])
    assert dt["next.reward"] == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4])

    # Confirm zero UMD import on pure-CPU path
    assert "ttnn" not in sys.modules
    assert "ttml" not in sys.modules


# ---------------------------------------------------------------------------
# Blackhole Hardware Tests (@pytest.mark.tt)
# ---------------------------------------------------------------------------


@pytest.mark.tt
def test_tdmpc_forward_backward_roundtrip_and_ema_parity() -> None:
    code = textwrap.dedent(
        """
        import copy, json, tempfile
        import numpy as np
        import torch
        import ttml, ttnn
        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.policies.tdmpc.configuration_tdmpc import TDMPCConfig
        from lerobot.policies.tdmpc.modeling_tdmpc import TDMPCPolicy
        from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGE, OBS_STATE, REWARD
        from tt_lerobot.models.tdmpc_ttml import TDMPCTOLDTTML, TDMPCTOLDTTMLConfig, compute_tdmpc_loss
        from tt_lerobot.serve.engines import attach_tt_inference

        def pcc(a, b):
            a = np.asarray(a, dtype=np.float64).reshape(-1)
            b = np.asarray(b, dtype=np.float64).reshape(-1)
            return float(np.corrcoef(a, b)[0, 1])

        def init_nonzero_heads(pol):
            with torch.no_grad():
                for m in [pol.model, pol.model_target]:
                    torch.nn.init.normal_(m._reward[-1].weight, 0.0, 0.04)
                    torch.nn.init.normal_(m._reward[-1].bias, 0.0, 0.02)
                    for q in m._Qs:
                        torch.nn.init.normal_(q[-1].weight, 0.0, 0.04)
                        torch.nn.init.normal_(q[-1].bias, 0.0, 0.02)
                    torch.nn.init.normal_(m._V[-1].weight, 0.0, 0.04)
                    torch.nn.init.normal_(m._V[-1].bias, 0.0, 0.02)
                for pt, pl in zip(pol.model_target.parameters(), pol.model.parameters()):
                    pt.copy_(pl + 0.02 * torch.randn_like(pl))

        results = {}
        ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
        try:
            for mode in ["keypoints", "image"]:
                torch.manual_seed(42)
                np.random.seed(42)
                if mode == "keypoints":
                    in_feats = {
                        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(2,)),
                        OBS_ENV_STATE: PolicyFeature(type=FeatureType.ENV, shape=(16,)),
                    }
                else:
                    in_feats = {
                        OBS_IMAGE: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 96, 96)),
                        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(2,)),
                    }
                cfg = TDMPCConfig(
                    input_features=in_feats,
                    output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
                    max_random_shift_ratio=0.0,
                    device="cpu",
                    push_to_hub=False,
                )
                pt_ref = TDMPCPolicy(cfg).float()
                init_nonzero_heads(pt_ref)
                pt_tt = copy.deepcopy(pt_ref)

                # 1. Forward parity on B=32
                obs_f = {OBS_STATE: torch.randn(32, 2)}
                if mode == "keypoints":
                    obs_f[OBS_ENV_STATE] = torch.randn(32, 16)
                else:
                    obs_f[OBS_IMAGE] = torch.rand(32, 3, 96, 96)
                act_f = torch.tanh(torch.randn(32, 2))
                pt_inf = copy.deepcopy(pt_ref).eval()
                attach_tt_inference(pt_inf)
                with torch.no_grad():
                    z_r = pt_ref.model.encode(obs_f)
                    zn_r, r_r = pt_ref.model.latent_dynamics_and_reward(z_r, act_f)
                    pi_r = pt_ref.model.pi(z_r)
                    v_r = pt_ref.model.V(z_r)
                    qs_r = pt_ref.model.Qs(z_r, act_f)

                    z_t = pt_inf.model.encode(obs_f)
                    zn_t, r_t = pt_inf.model.latent_dynamics_and_reward(z_t, act_f)
                    pi_t = pt_inf.model.pi(z_t)
                    v_t = pt_inf.model.V(z_t)
                    qs_t = pt_inf.model.Qs(z_t, act_f)

                fwd_pccs = {
                    "encode": pcc(z_t, z_r),
                    "dynamics": pcc(zn_t, zn_r),
                    "reward": pcc(r_t, r_r),
                    "pi": pcc(pi_t, pi_r),
                    "V": pcc(v_t, v_r),
                    "Qs": pcc(qs_t, qs_r),
                }

                # 2. Full horizon-5 loss + backward gradient parity (with padding masks)
                B, H = 16, cfg.horizon
                batch = {
                    OBS_STATE: torch.randn(B, H + 1, 2),
                    ACTION: torch.tanh(torch.randn(B, H, 2)),
                    REWARD: torch.rand(B, H),
                    "observation.state_is_pad": torch.zeros(B, H + 1, dtype=torch.bool),
                    "action_is_pad": torch.zeros(B, H, dtype=torch.bool),
                    "next.reward_is_pad": torch.zeros(B, H, dtype=torch.bool),
                    "index": torch.arange(B),
                }
                batch["action_is_pad"][-1, -2:] = True
                batch["next.reward_is_pad"][-1, -1:] = True
                batch["observation.state_is_pad"][-1, -1:] = True
                if mode == "keypoints":
                    batch[OBS_ENV_STATE] = torch.randn(B, H + 1, 16)
                else:
                    batch[OBS_IMAGE] = torch.rand(B, H + 1, 3, 96, 96)

                orig_choice = np.random.choice
                drawn = []
                def _rec(*a, **kw):
                    r = orig_choice(*a, **kw)
                    drawn.append(tuple(int(x) for x in r))
                    return r
                np.random.choice = _rec
                try:
                    pt_ref.zero_grad()
                    loss_ref, _ = pt_ref.forward(copy.deepcopy(batch))
                    loss_ref.backward()
                finally:
                    np.random.choice = orig_choice

                tt_model = TDMPCTOLDTTML(TDMPCTOLDTTMLConfig.from_tdmpc_policy(pt_tt), include_target=True)
                tt_model.load_from_tdmpc_policy(pt_tt)
                tt_model.train()

                pt_tt.zero_grad()
                loss_tt, _, bwd_hook = compute_tdmpc_loss(
                    tt_model, pt_tt, batch, is_train=True, apply_random_shift=False,
                    v_q_indices=drawn[0], pi_q_indices=drawn[1],
                )
                loss_tt.backward(False)
                if bwd_hook is not None:
                    bwd_hook()
                loss_tt_val = float(loss_tt.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
                loss_ref_val = float(loss_ref.item())
                ttml.autograd.AutoContext.get_instance().reset_graph()

                params = tt_model.parameters()
                def g_tt(suf):
                    k = next(k for k in params if k.endswith(suf))
                    return ttnn.to_torch(params[k].get_grad()).float().numpy()[0, 0]

                grad_pccs = {
                    "state_enc_fc1": pcc(g_tt("/state_enc/fc1/weight"), pt_ref.model._encoder.state_enc_layers[0].weight.grad),
                    "state_enc_fc2": pcc(g_tt("/state_enc/fc2/weight"), pt_ref.model._encoder.state_enc_layers[2].weight.grad),
                    "dynamics_fc1": pcc(g_tt("/dynamics/fc1/weight"), pt_ref.model._dynamics[0].weight.grad),
                    "dynamics_fc3": pcc(g_tt("/dynamics/fc3/weight"), pt_ref.model._dynamics[6].weight.grad),
                    "reward_fc1": pcc(g_tt("/reward/fc1/weight"), pt_ref.model._reward[0].weight.grad),
                    "reward_fc3": pcc(g_tt("/reward/fc3/weight"), pt_ref.model._reward[6].weight.grad),
                    "pi_fc1": pcc(g_tt("/pi/fc1/weight"), pt_ref.model._pi[0].weight.grad),
                    "pi_fc3": pcc(g_tt("/pi/fc3/weight"), pt_ref.model._pi[6].weight.grad),
                    "Q0_fc1": pcc(g_tt("/Qs/0/fc1/weight"), pt_ref.model._Qs[0][0].weight.grad),
                    "Q0_fc3": pcc(g_tt("/Qs/0/fc3/weight"), pt_ref.model._Qs[0][5].weight.grad),
                    "Q4_fc1": pcc(g_tt("/Qs/4/fc1/weight"), pt_ref.model._Qs[4][0].weight.grad),
                    "V_fc1": pcc(g_tt("/V/fc1/weight"), pt_ref.model._V[0].weight.grad),
                    "V_fc3": pcc(g_tt("/V/fc3/weight"), pt_ref.model._V[5].weight.grad),
                }
                if mode == "keypoints":
                    grad_pccs["env_enc_fc1"] = pcc(g_tt("/env_state_enc/fc1/weight"), pt_ref.model._encoder.env_state_enc_layers[0].weight.grad)
                else:
                    grad_pccs["img_proj_fc"] = pcc(g_tt("/image_proj/fc/weight"), pt_ref.model._encoder.image_enc_layers[9].weight.grad)
                    grad_pccs["img_conv0"] = pcc(pt_tt.model._encoder.image_enc_layers[0].weight.grad, pt_ref.model._encoder.image_enc_layers[0].weight.grad)

                # 3. Lossless checkpoint round-trip & EMA parity
                with tempfile.TemporaryDirectory() as td:
                    pt_a = copy.deepcopy(pt_tt)
                    tt_model.export_to_tdmpc_policy(pt_a)
                    pt_a.save_pretrained(td)
                    pt_rel = TDMPCPolicy.from_pretrained(td).float()
                    tt_m2 = TDMPCTOLDTTML(TDMPCTOLDTTMLConfig.from_tdmpc_policy(pt_rel), include_target=True)
                    tt_m2.load_from_tdmpc_policy(pt_rel)
                    pt_b = copy.deepcopy(pt_rel)
                    tt_m2.export_to_tdmpc_policy(pt_b)
                    rt_max_diff = max(
                        float((p1 - p2).abs().max().item())
                        for p1, p2 in zip(pt_a.parameters(), pt_b.parameters(), strict=True)
                    )

                pt_ema_ref = copy.deepcopy(pt_a)
                pt_ema_ref.update()
                tt_model.update_target_ema(pt_policy=pt_a)
                tt_model.export_to_tdmpc_policy(pt_a)
                ema_max_diff = max(
                    float((p1 - p2).abs().max().item())
                    for p1, p2 in zip(pt_a.model_target.parameters(), pt_ema_ref.model_target.parameters(), strict=True)
                )

                results[mode] = {
                    "fwd_pccs": fwd_pccs,
                    "loss_ref": loss_ref_val,
                    "loss_tt": loss_tt_val,
                    "loss_rel_err": abs(loss_tt_val - loss_ref_val) / max(abs(loss_ref_val), 1e-8),
                    "grad_pccs": grad_pccs,
                    "roundtrip_max_diff": rt_max_diff,
                    "ema_max_diff": ema_max_diff,
                }
            print("RESULT_JSON:" + json.dumps(results))
        finally:
            ttml.close_device_mesh()
        """
    )
    res = _run_py(code, timeout=240)
    print(f"\n[TD-MPC Forward/Grad/Roundtrip Parity] {json.dumps(res, indent=2)}")
    for mode in ("keypoints", "image"):
        r = res[mode]
        for head, val in r["fwd_pccs"].items():
            assert val >= 0.9999, f"[{mode}] Low forward PCC for {head}: {val}"
        assert r["loss_rel_err"] < 0.01, f"[{mode}] Loss rel err >= 1%: {r['loss_rel_err']}"
        for name, val in r["grad_pccs"].items():
            assert val >= 0.995, f"[{mode}] Low grad PCC for {name}: {val}"
        assert r["roundtrip_max_diff"] < 1e-6, f"[{mode}] Roundtrip diff: {r['roundtrip_max_diff']}"
        assert r["ema_max_diff"] < 5e-3, f"[{mode}] EMA diff: {r['ema_max_diff']}"


@pytest.mark.tt
def test_tdmpc_cem_mppi_planning_parity_and_latency() -> None:
    code = textwrap.dedent(
        """
        import copy, json, time
        import numpy as np
        import torch
        import ttml
        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.policies.tdmpc.configuration_tdmpc import TDMPCConfig
        from lerobot.policies.tdmpc.modeling_tdmpc import TDMPCPolicy
        from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE
        from tt_lerobot.serve.engines import attach_tt_inference

        def pcc(a, b):
            a = np.asarray(a, dtype=np.float64).reshape(-1)
            b = np.asarray(b, dtype=np.float64).reshape(-1)
            return float(np.corrcoef(a, b)[0, 1])

        torch.manual_seed(42)
        np.random.seed(42)
        cfg = TDMPCConfig(
            input_features={
                OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(2,)),
                OBS_ENV_STATE: PolicyFeature(type=FeatureType.ENV, shape=(16,)),
            },
            output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
            device="cpu",
            push_to_hub=False,
        )
        pt_ref = TDMPCPolicy(cfg).float().eval()
        with torch.no_grad():
            torch.nn.init.normal_(pt_ref.model._reward[-1].weight, 0.0, 0.1)
            for q in pt_ref.model._Qs:
                torch.nn.init.normal_(q[-1].weight, 0.0, 0.1)
            torch.nn.init.normal_(pt_ref.model._V[-1].weight, 0.0, 0.1)

        pt_tt = copy.deepcopy(pt_ref).eval()

        ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
        try:
            attach_tt_inference(pt_tt)
            z4 = torch.sigmoid(torch.randn(4, cfg.latent_dim))
            z1 = z4[:1].clone()

            # 1. estimate_value parity on full N=563 trajectories x horizon=5
            z563 = z1.repeat(563, 1)
            acts563 = torch.clamp(torch.randn(cfg.horizon, 563, 2), -1.0, 1.0)
            torch.manual_seed(888)
            val_ref = pt_ref.estimate_value(z563, acts563)
            torch.manual_seed(888)
            val_tt = pt_tt.estimate_value(z563, acts563)
            est_val_pcc = pcc(val_tt, val_ref)

            # 2. Full 6-iteration CEM/MPPI plan() converged trajectory mean parity
            pt_ref.reset(); pt_tt.reset()
            torch.manual_seed(777)
            _ = pt_ref.plan(z4)
            torch.manual_seed(777)
            _ = pt_tt.plan(z4)
            cem_mean_pcc = pcc(pt_tt._prev_mean, pt_ref._prev_mean)

            # 3. Warmed latency benchmark (N=563, 6 iters, H=5)
            pt_tt.reset()
            for _ in range(2):
                _ = pt_tt.plan(z1)
            t0 = time.perf_counter()
            for _ in range(10):
                _ = pt_tt.plan(z1)
            bh_plan_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

            pt_ref.reset()
            t0 = time.perf_counter()
            for _ in range(5):
                _ = pt_ref.plan(z1)
            cpu_plan_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

            print("RESULT_JSON:" + json.dumps({
                "estimate_value_pcc": est_val_pcc,
                "cem_mean_pcc": cem_mean_pcc,
                "bh_plan_ms": bh_plan_ms,
                "bh_ms_per_action": bh_plan_ms / float(cfg.n_action_repeats),
                "cpu_plan_ms": cpu_plan_ms,
                "speedup_vs_cpu": cpu_plan_ms / max(bh_plan_ms, 1e-6),
            }))
        finally:
            ttml.close_device_mesh()
        """
    )
    res = _run_py(code, timeout=240)
    print(f"\n[TD-MPC CEM/MPPI Planning Parity] {json.dumps(res, indent=2)}")
    assert res["estimate_value_pcc"] >= 0.999
    assert res["cem_mean_pcc"] >= 0.995
    assert res["bh_plan_ms"] < 100.0


@pytest.mark.tt
def test_tdmpc_unified_train_and_pusht_eval_e2e(tmp_path: Path) -> None:
    bin_dir = Path(sys.executable).parent
    out_dir = tmp_path / "tdmpc_pusht_e2e"
    train_cmd = (
        f"SDL_VIDEODRIVER=dummy MUJOCO_GL=egl "
        f"{bin_dir / 'tt-lerobot-train'} "
        f"--policy.type=tdmpc --policy.push_to_hub=false "
        f"--dataset.repo_id=lerobot/pusht_keypoints "
        f"--steps=200 --batch_size=64 --log_freq=50 --save_freq=200 "
        f"--trackio.enable=false --output_dir={out_dir}"
    )
    proc = subprocess.run(
        _tt_subproc_cmd(train_cmd), cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=300
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"TD-MPC train failed rc={proc.returncode}:\nSTDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}"
        )
    summary = json.loads((out_dir / "train_summary.json").read_text())
    ckpt_dir = out_dir / "pretrained_model"
    assert summary["policy_type"] == "tdmpc"
    assert summary["completed_steps"] == 200
    assert (ckpt_dir / "model.safetensors").is_file()
    assert summary["final_loss"] < summary["initial_loss"] * 0.25

    # Reload exported checkpoint in unmodified TDMPCPolicy, attach Blackhole inference, run closed-loop PushT-v0
    eval_code = textwrap.dedent(
        f"""
        import json, time
        import torch, ttml
        from lerobot.envs.configs import PushtEnvConfig
        from lerobot.envs.factory import make_env, make_env_pre_post_processors
        from lerobot.envs.utils import close_envs
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.tdmpc.modeling_tdmpc import TDMPCPolicy
        from lerobot.scripts.lerobot_eval import eval_policy_all
        from tt_lerobot.serve.engines import attach_tt_inference

        ckpt = {str(ckpt_dir)!r}
        pol = TDMPCPolicy.from_pretrained(ckpt).to("cpu").eval()
        pre, post = make_pre_post_processors(
            policy_cfg=pol.config, pretrained_path=ckpt, preprocessor_overrides={{"device_processor": {{"device": "cpu"}}}}
        )
        env_cfg = PushtEnvConfig(obs_type="environment_state_agent_pos", episode_length=100)
        env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=pol.config)

        ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
        try:
            attach_tt_inference(pol)
            envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
            try:
                t0 = time.perf_counter()
                info = eval_policy_all(
                    envs=envs, policy=pol,
                    env_preprocessor=env_pre, env_postprocessor=env_post,
                    preprocessor=pre, postprocessor=post,
                    n_episodes=2, max_episodes_rendered=0, videos_dir=None,
                    start_seed=42, max_episode_steps=100,
                )
                dt = time.perf_counter() - t0
                print("RESULT_JSON:" + json.dumps({{
                    "overall": info["overall"],
                    "ms_per_env_step": dt / 200.0 * 1000.0,
                }}))
            finally:
                close_envs(envs)
        finally:
            ttml.close_device_mesh()
        """
    )
    eval_res = _run_py(eval_code, timeout=240)
    print(f"\n[TD-MPC E2E Train + Closed-Loop PushT] summary={json.dumps(summary)} eval={json.dumps(eval_res)}")
    assert eval_res["overall"]["n_episodes"] == 2
    assert eval_res["ms_per_env_step"] < 50.0
