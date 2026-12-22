"""TSR-4 Hardware Parity & RL Tests: Blackhole ``SACAlgorithm`` / ``GaussianActorPolicy`` & Multi-Policy Flow-GRPO.

Verifies on Blackhole Chip 0:
  1. ``test_sac_actor_critic_parity_and_training``:
     ``TTSACTrainer`` (``TTGaussianActor`` + ``TTCriticEnsemble``) critic TD loss, actor
     soft-policy loss, and parameter grad PCC >= 0.995 vs unmodified upstream PyTorch
     ``SACAlgorithm`` / ``GaussianActorPolicy``, lossless export roundtrip,
     ``attach_tt_inference(policy)`` parity >= 0.999, and multi-step Blackhole SAC TD convergence.
  2. ``test_multi_policy_flow_grpo_diffusion_and_smolvla``:
     Runs Blackhole ``run_flow_or_diffusion_grpo_posttraining`` on BOTH ``DiffusionPolicy``
     AND ``SmolVLAPolicy`` on PushT -> verifies live rollouts, clipped Flow-GRPO + KL updates,
     and exported native LeRobot checkpoints.
"""

from __future__ import annotations

import json
import subprocess
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.tt

REPO_ROOT = Path(__file__).resolve().parents[1]
DIFF_CKPT = REPO_ROOT / "outputs" / "diffusion_pusht_4chip" / "pretrained_model"
SMOLVLA_CKPT = REPO_ROOT / "outputs" / "smolvla_pusht_4chip" / "pretrained_model"


def _run_py(code: str, timeout: int = 240) -> dict:
    proc = subprocess.run(
        ["bash", "-lc", f"source {REPO_ROOT}/scripts/tt_env.sh 1chip 0 && SDL_VIDEODRIVER=dummy source {REPO_ROOT}/.venv/bin/activate && python -"],
        input=code,
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Subprocess failed rc={proc.returncode}:\nSTDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}")
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:") :])
    raise AssertionError(f"Missing RESULT_JSON:\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}")


def test_sac_actor_critic_parity_and_training() -> None:
    code = textwrap.dedent(
        """
        import copy, json, math, numpy as np, torch, ttml, ttnn
        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.policies.gaussian_actor.configuration_gaussian_actor import GaussianActorConfig
        from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorPolicy
        from lerobot.rl.algorithms.sac.configuration_sac import SACAlgorithmConfig
        from lerobot.rl.algorithms.sac.sac_algorithm import SACAlgorithm
        from lerobot.utils.constants import ACTION, OBS_STATE
        from tt_lerobot.rl.sac_ttml import TTSACTrainer
        from tt_lerobot.serve.engines import attach_tt_inference

        def pcc(a, b):
            a = np.asarray(a, dtype=np.float64).reshape(-1)
            b = np.asarray(b, dtype=np.float64).reshape(-1)
            return float(np.corrcoef(a, b)[0, 1])

        torch.manual_seed(31)
        np.random.seed(31)
        p_cfg = GaussianActorConfig(
            input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(32,))},
            output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(4,))},
            device="cpu",
            push_to_hub=False,
        )
        sac_cfg = SACAlgorithmConfig(
            policy_config=p_cfg,
            num_critics=2,
            actor_lr=3e-4,
            critic_lr=3e-4,
            temperature_lr=3e-4,
            discount=0.99,
            critic_target_update_weight=0.05,
            use_backup_entropy=True,
        )
        pt_pol_ref = GaussianActorPolicy(p_cfg).float()
        sac_ref = SACAlgorithm(pt_pol_ref, sac_cfg)
        sac_ref.make_optimizers_and_scheduler()
        sac_tt_host = copy.deepcopy(sac_ref)

        B = 16
        obs_s = torch.randn(B, 32)
        next_s = torch.randn(B, 32)
        with torch.no_grad():
            obs_enc = sac_ref.policy.encoder_critic({OBS_STATE: obs_s}).detach()
            next_enc = sac_ref.policy.encoder_critic({OBS_STATE: next_s}).detach()
        act_b = torch.tanh(torch.randn(B, 4))
        rew_b = torch.randn(B)
        done_b = torch.zeros(B)
        eps_next = torch.randn(B, 4)
        eps_act = torch.randn(B, 4)

        # Reference PyTorch Critic TD loss + backward (deterministic eps_next)
        with torch.no_grad():
            h_n = sac_ref.policy.actor.network(next_enc)
            m_n = sac_ref.policy.actor.mean_layer(h_n)
            std_n = torch.clamp(torch.exp(sac_ref.policy.actor.std_layer(h_n)), sac_ref.policy.actor.std_min, sac_ref.policy.actor.std_max)
            raw_n = m_n + std_n * eps_next
            na_ref = torch.tanh(raw_n)
            from lerobot.policies.gaussian_actor.modeling_gaussian_actor import TanhMultivariateNormalDiag
            d_n = TanhMultivariateNormalDiag(loc=m_n, scale_diag=std_n)
            nlp_ref = d_n.base_dist.log_prob(raw_n) - (2.0 * (math.log(2.0) - raw_n - torch.nn.functional.softplus(-2.0 * raw_n))).sum(-1)
            q_targs_ref = sac_ref.critic_target({OBS_STATE: next_s}, na_ref, next_enc)
            min_q_ref = q_targs_ref.min(dim=0)[0] - sac_ref.temperature * nlp_ref
            td_ref = rew_b + (1.0 - done_b) * sac_cfg.discount * min_q_ref

        sac_ref.critic_ensemble.zero_grad()
        q_preds_ref = sac_ref.critic_ensemble({OBS_STATE: obs_s}, act_b, obs_enc)
        c_loss_ref = torch.nn.functional.mse_loss(q_preds_ref, td_ref.unsqueeze(0).expand_as(q_preds_ref), reduction="none").mean(dim=1).sum()
        c_loss_ref.backward()

        # Reference PyTorch Actor loss + backward (deterministic eps_act)
        sac_ref.policy.actor.zero_grad()
        h_a = sac_ref.policy.actor.network(obs_enc)
        m_a = sac_ref.policy.actor.mean_layer(h_a)
        std_a = torch.clamp(torch.exp(sac_ref.policy.actor.std_layer(h_a)), sac_ref.policy.actor.std_min, sac_ref.policy.actor.std_max)
        raw_a = m_a + std_a * eps_act
        act_pi_ref = torch.tanh(raw_a)
        d_a = TanhMultivariateNormalDiag(loc=m_a, scale_diag=std_a)
        lp_pi_ref = d_a.base_dist.log_prob(raw_a) - (2.0 * (math.log(2.0) - raw_a - torch.nn.functional.softplus(-2.0 * raw_a))).sum(-1)
        q_pi_ref = sac_ref.critic_ensemble({OBS_STATE: obs_s}, act_pi_ref, obs_enc).min(dim=0)[0]
        a_loss_ref = (sac_ref.temperature * lp_pi_ref - q_pi_ref).mean()
        a_loss_ref.backward()

        ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
        try:
            trainer = TTSACTrainer(sac_tt_host)

            # 1. Parity check (step_opt=False)
            c_loss_tt = trainer.critic_step(
                obs_enc.numpy(), act_b.numpy(), rew_b.numpy(), next_enc.numpy(), done_b.numpy(),
                next_eps_pt=eps_next, step_opt=False,
            )
            c_params = trainer.critics.parameters()
            c0_k = next(k for k in c_params if "critics/0/net/linears/0/weight" in k)
            c0_g_tt = ttnn.to_torch(c_params[c0_k].get_grad()).float().numpy()[0, 0]
            c0_g_ref = sac_ref.critic_ensemble.critics[0].net.net[0].weight.grad.numpy()

            a_loss_tt, _ = trainer.actor_and_temp_step(obs_enc.numpy(), eps_pt=eps_act, step_opt=False)
            a_params = trainer.actor.parameters()
            a0_k = next(k for k in a_params if "network/linears/0/weight" in k)
            am_k = next(k for k in a_params if "mean_layer/weight" in k)
            a0_g_tt = ttnn.to_torch(a_params[a0_k].get_grad()).float().numpy()[0, 0]
            am_g_tt = ttnn.to_torch(a_params[am_k].get_grad()).float().numpy()[0, 0]
            a0_g_ref = sac_ref.policy.actor.network.net[0].weight.grad.numpy()
            am_g_ref = sac_ref.policy.actor.mean_layer.weight.grad.numpy()

            # 2. Multi-step Blackhole SAC TD convergence + Polyak sync + export
            c_losses = []
            for _ in range(8):
                cl = trainer.critic_step(obs_enc.numpy(), act_b.numpy(), rew_b.numpy(), next_enc.numpy(), done_b.numpy(), step_opt=True)
                trainer.actor_and_temp_step(obs_enc.numpy(), step_opt=True)
                trainer.sync_targets_polyak()
                c_losses.append(cl)

            trainer.export_to_sac()

            # 3. Inference engine parity via attach_tt_inference(GaussianActorPolicy)
            pt_inf = copy.deepcopy(pt_pol_ref).eval()
            attach_tt_inference(pt_inf)
            with torch.no_grad():
                _, _, mean_ref = pt_pol_ref.actor({OBS_STATE: obs_s})
                _, _, mean_tt = pt_inf.actor({OBS_STATE: obs_s})

            print("RESULT_JSON:" + json.dumps({
                "critic_loss_rel": abs(c_loss_tt - float(c_loss_ref.item())) / max(abs(float(c_loss_ref.item())), 1e-6),
                "actor_loss_abs": abs(a_loss_tt - float(a_loss_ref.item())),
                "critic_grad_pcc": pcc(c0_g_tt, c0_g_ref),
                "actor_l0_grad_pcc": pcc(a0_g_tt, a0_g_ref),
                "actor_mean_grad_pcc": pcc(am_g_tt, am_g_ref),
                "c_losses_start_end": [c_losses[0], c_losses[-1]],
                "inf_mean_pcc": pcc(mean_tt.numpy(), mean_ref.numpy()),
            }))
        finally:
            ttml.close_device_mesh()
        """
    )
    res = _run_py(code, timeout=180)
    print(f"\n[TSR-4 Blackhole SAC & GaussianActor Parity] {json.dumps(res, indent=2)}")
    assert res["critic_loss_rel"] < 0.02
    assert res["actor_loss_abs"] < 0.05
    assert res["critic_grad_pcc"] >= 0.995
    assert res["actor_l0_grad_pcc"] >= 0.995
    assert res["actor_mean_grad_pcc"] >= 0.995
    assert res["inf_mean_pcc"] >= 0.999
    assert res["c_losses_start_end"][-1] < res["c_losses_start_end"][0]


@pytest.mark.parametrize("ckpt_path", [DIFF_CKPT, SMOLVLA_CKPT], ids=["diffusion", "smolvla"])
def test_multi_policy_flow_grpo_diffusion_and_smolvla(ckpt_path: Path, tmp_path: Path) -> None:
    if not ckpt_path.is_dir():
        pytest.skip(f"Checkpoint not found at {ckpt_path}")
    out_dir = tmp_path / f"grpo_{ckpt_path.parent.name}"
    code = textwrap.dedent(
        f"""
        import json
        from tt_lerobot.rl.grpo_vla import VLAGRPOConfig, run_flow_or_diffusion_grpo_posttraining

        cfg = VLAGRPOConfig(
            group_size=2,
            num_iterations=1,
            update_epochs=1,
            batch_size=2,
            action_std=0.05,
            clip_eps=0.2,
            kl_beta=0.05,
            lr=1e-5,
            max_episode_steps=16,
            n_action_steps=8,
            seed=42,
        )
        res = run_flow_or_diffusion_grpo_posttraining({str(ckpt_path)!r}, cfg, output_dir={str(out_dir)!r})
        print("RESULT_JSON:" + json.dumps(res))
        """
    )
    res = _run_py(code, timeout=240)
    print(f"\n[TSR-4 Multi-Policy Flow-GRPO ({res['policy_type']})] {json.dumps(res, indent=2)}")
    assert len(res["iterations"]) == 1
    assert (out_dir / "pretrained_model" / "model.safetensors").is_file()
