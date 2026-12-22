"""Group Relative Policy Optimization (GRPO) for Robotics Policies on Blackhole TTML (Track 3C).

Bridges closed-loop Blackhole policy rollouts (with simulator rewards or Blackhole
``Robometer-4B`` / ``TOPReward`` learned rewards) directly to a clipped GRPO policy-gradient
update with KL anchoring to the SFT reference policy on Tenstorrent Blackhole ``ttml``:

  1. For each initial state (prompt/seed), roll out a group of ``G`` stochastic trajectories
     under ``pi_old(a | o) = N(mu_old(o), sigma^2 I)``, collecting action-chunk observations,
     executed actions ``a_t``, old log-probs ``log pi_old(a_t | o_t)``, SFT reference means
     ``mu_ref(o_t)``, and episode rewards ``R_1, ..., R_G``.
  2. Compute GRPO group-normalized advantages:
       ``A_g = (R_g - mean(R_1..G)) / (std(R_1..G) + eps)``
  3. On Blackhole ``ttml``, compute exact Gaussian log-prob ratio & clipped GRPO objective:
       ``log_pi_theta = -||a - mu_theta(o)||^2 / (2 * sigma^2)`` (summed over action chunk)
       ``ratio = exp(clamp(log_pi_theta - log_pi_old, -5, 5))``
       ``L_clip = -min(ratio * A, clip(ratio, 1 - eps_clip, 1 + eps_clip) * A)``
       ``L_kl   = beta_kl * mean(||mu_theta(o) - mu_ref(o)||^2) / (2 * sigma^2)``
       ``L_grpo = mean(L_clip) + L_kl``
     with exact analytical backward in ``ttml`` autograd so every transformer weight in the
     Blackhole policy updates directly from RL reward feedback!
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch


@dataclass
class VLAGRPOConfig:
    group_size: int = 4  # G rollouts per initial state
    num_iterations: int = 3
    update_epochs: int = 2
    batch_size: int = 8
    action_std: float = 0.08  # Exploration std in normalized action space
    clip_eps: float = 0.2
    kl_beta: float = 0.05
    lr: float = 2e-5
    grad_clip_norm: float = 1.0
    max_episode_steps: int = 120
    n_action_steps: int = 8
    seed: int = 42


@dataclass
class GRPOBatch:
    """Collected rollout transition group ready for Blackhole ``ttml`` GRPO updates."""

    obs_batches: List[Dict[str, torch.Tensor]]  # Preprocessed policy inputs per chunk decision
    executed_actions_norm: np.ndarray  # [N, T, D] normalized actions actually executed
    ref_means_norm: np.ndarray  # [N, T, D] SFT reference means
    old_means_norm: np.ndarray  # [N, T, D] rollout policy means
    advantages: np.ndarray  # [N] GRPO group-relative advantages
    episode_rewards: List[float]


def compute_group_advantages(group_rewards: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute GRPO group-relative advantages ``(r - mean(r)) / (std(r) + eps)``."""
    r = np.asarray(group_rewards, dtype=np.float32)
    mean = float(np.mean(r))
    std = float(np.std(r))
    if std < 1e-8:
        return np.zeros_like(r, dtype=np.float32)
    return ((r - mean) / (std + eps)).astype(np.float32)


def _grpo_clipped_surrogate_fn(
    mu_theta: Any,
    executed_actions: Any,
    old_means: Any,
    ref_means: Any,
    advantages: Any,
    *,
    action_std: float,
    clip_eps: float,
    kl_beta: float,
) -> Tuple[Any, float, float]:
    """Exact differentiable GRPO surrogate + KL anchor loss in Blackhole ``ttml`` autograd."""
    import ttml
    import ttnn

    mu_np = mu_theta.to_numpy(ttnn.DataType.FLOAT32)  # [B, 1, T, D]
    act_np = executed_actions.to_numpy(ttnn.DataType.FLOAT32)
    old_np = old_means.to_numpy(ttnn.DataType.FLOAT32)
    ref_np = ref_means.to_numpy(ttnn.DataType.FLOAT32)
    adv_np = advantages.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)  # [B]

    B, _, T, D = mu_np.shape
    inv_var = 1.0 / (float(action_std) ** 2)
    scale = 1.0 / float(T * D)

    # Mean-normalized per-sample Gaussian log-prob (keeps exp(delta_logp) O(1) for any T*D)
    diff_new = act_np - mu_np
    diff_old = act_np - old_np
    logp_new = -0.5 * inv_var * scale * np.sum(diff_new * diff_new, axis=(1, 2, 3))  # [B]
    logp_old = -0.5 * inv_var * scale * np.sum(diff_old * diff_old, axis=(1, 2, 3))  # [B]
    delta = np.clip(logp_new - logp_old, -5.0, 5.0)
    ratio = np.exp(delta)  # [B]

    clipped_ratio = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    surr1 = ratio * adv_np
    surr2 = clipped_ratio * adv_np
    unclipped = (surr1 <= surr2) & (delta > -5.0) & (delta < 5.0)

    pg_loss_val = float(-np.mean(np.minimum(surr1, surr2)))
    diff_kl = mu_np - ref_np
    kl_loss_val = float(0.5 * kl_beta * inv_var * np.mean(diff_kl * diff_kl))
    total_loss_val = pg_loss_val + kl_loss_val

    pg_coeff = np.where(unclipped, -ratio * adv_np, 0.0).astype(np.float32) * (inv_var * scale / float(B))
    grad_pg = pg_coeff[:, None, None, None] * diff_new
    grad_kl = (kl_beta * inv_var / float(B * T * D)) * diff_kl
    grad_mu = np.ascontiguousarray(grad_pg + grad_kl, dtype=np.float32)

    class _GRPOLossFunction(ttml.autograd.Function):
        @staticmethod
        def forward(ctx, mu_t):
            ctx.save_for_backward(grad_mu)
            return ttml.autograd.Tensor.from_numpy(
                np.array([[[[total_loss_val]]]], dtype=np.float32),
                ttnn.Layout.TILE,
                ttnn.DataType.BFLOAT16,
            )

        @staticmethod
        def backward(ctx, grad_output):
            (g_mu_np,) = ctx.saved_tensors
            g_out = float(ttnn.to_torch(grad_output).float().reshape(-1)[0].item())
            return ttml.autograd.Tensor.from_numpy(
                np.ascontiguousarray(g_mu_np * g_out, dtype=np.float32),
                ttnn.Layout.TILE,
                ttnn.DataType.BFLOAT16,
            ).get_value()

    out = _GRPOLossFunction.apply(mu_theta)
    return out, pg_loss_val, kl_loss_val


def grpo_action_chunk_loss_ttml(
    mu_theta: Any,
    executed_actions: Any,
    old_means: Any,
    ref_means: Any,
    advantages: Any,
    *,
    action_std: float = 0.08,
    clip_eps: float = 0.2,
    kl_beta: float = 0.05,
) -> Tuple[Any, float, float]:
    """Compute clipped GRPO surrogate + KL-to-reference loss on Blackhole ``ttml``."""
    return _grpo_clipped_surrogate_fn(
        mu_theta,
        executed_actions,
        old_means,
        ref_means,
        advantages,
        action_std=action_std,
        clip_eps=clip_eps,
        kl_beta=kl_beta,
    )


def run_act_pusht_grpo_posttraining(
    checkpoint_path: str | Path,
    cfg: VLAGRPOConfig,
    *,
    reward_fn: Optional[Callable[[List[np.ndarray], float], float]] = None,
    output_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Run closed-loop GRPO RL post-training of a Blackhole ``ACTPolicy`` on ``gym_pusht/PushT-v0``.

    Performs live stochastic rollouts on Blackhole, scores each group of ``G`` rollouts
    (via PushT env reward or custom reward_fn such as Blackhole ``Robometer-4B``), computes
    GRPO group-relative advantages, and updates the Blackhole ``ACTTTML`` transformer with
    clipped GRPO + KL-to-SFT-reference loss.
    """
    import ttml
    import ttnn
    from lerobot.envs.factory import make_env, make_env_config
    from lerobot.envs.utils import preprocess_observation
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.scripts.lerobot_eval import prepare_canonical_observation

    from tt_lerobot.models.act_ttml import ACTTTML, ACTTTMLConfig, extract_act_inputs

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)

    ckpt_str = str(checkpoint_path)
    pt_policy = ACTPolicy.from_pretrained(ckpt_str)
    pt_policy.to("cpu").eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=pt_policy.config,
        pretrained_path=ckpt_str,
        preprocessor_overrides={"device_processor": {"device": "cpu"}},
    )

    env_cfg = make_env_config("pusht", episode_length=cfg.max_episode_steps)
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    vec_env = next(iter(next(iter(envs.values())).values()))

    ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
    try:
        tt_cfg = ACTTTMLConfig.from_act_policy(pt_policy)
        tt_model = ACTTTML(tt_cfg)
        tt_model.load_from_act_policy(pt_policy)
        tt_model.train()

        # Frozen SFT reference model on Blackhole for exact KL anchor
        ref_model = ACTTTML(tt_cfg)
        ref_model.load_from_act_policy(pt_policy)
        ref_model.eval()

        trainable = tt_model.trainable_parameters()
        opt = ttml.optimizers.AdamW(
            trainable,
            ttml.optimizers.AdamWConfig.make(
                lr=cfg.lr, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True
            ),
        )

        def _predict_chunk(model: ACTTTML, proc_obs: Dict[str, torch.Tensor]) -> np.ndarray:
            inp = extract_act_inputs(pt_policy, proc_obs, training=False)
            with ttml.common.utils.no_grad():
                ah, _, _ = model(
                    state=inp["state"],
                    env_state=inp["env_state"],
                    cam_features=inp["cam_features"],
                    cam_pos_embed=inp["cam_pos_embed"],
                    decoder_zeros=inp["decoder_zeros"],
                    enc_mask=inp["enc_mask"],
                    dec_self_mask=inp["dec_self_mask"],
                    dec_cross_mask=inp["dec_cross_mask"],
                    zero_latent=inp["zero_latent"],
                )
            return ah.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :]  # [1, T, D]

        iter_logs: List[Dict[str, Any]] = []
        t_start = time.perf_counter()

        for it in range(cfg.num_iterations):
            group_seed = int(cfg.seed + it * 100)
            group_rewards: List[float] = []
            group_transitions: List[Tuple[Dict[str, torch.Tensor], np.ndarray, np.ndarray, np.ndarray, int]] = []

            # 1. Collect G stochastic rollouts from the SAME initial seed (GRPO group)
            prep_obs = (
                prepare_canonical_observation
                if vec_env.metadata.get("canonical_observations", False)
                else preprocess_observation
            )
            for g in range(cfg.group_size):
                raw_obs, _ = vec_env.reset(seed=[group_seed])
                frames: List[np.ndarray] = []
                max_r = 0.0
                steps = 0
                while steps < cfg.max_episode_steps:
                    obs_t = prep_obs(raw_obs)
                    if "pixels" in raw_obs:
                        frames.append(np.asarray(raw_obs["pixels"][0]))
                    elif "observation.image" in raw_obs:
                        frames.append(np.asarray(raw_obs["observation.image"][0]))
                    proc_obs = preprocessor(obs_t)

                    mu_old = _predict_chunk(tt_model, proc_obs)  # [1, T, D]
                    mu_ref = _predict_chunk(ref_model, proc_obs)  # [1, T, D]
                    eps = rng.normal(0.0, cfg.action_std, size=mu_old.shape).astype(np.float32)
                    act_norm = mu_old + eps

                    group_transitions.append((proc_obs, act_norm[0], mu_old[0], mu_ref[0], g))

                    # Execute first n_action_steps actions in PushT
                    for k in range(min(cfg.n_action_steps, act_norm.shape[1])):
                        if steps >= cfg.max_episode_steps:
                            break
                        a_env = postprocessor(torch.from_numpy(act_norm[:, k, :])).cpu().numpy()
                        raw_obs, rew, term, trunc, _ = vec_env.step(a_env)
                        max_r = max(max_r, float(rew[0]))
                        steps += 1
                        if bool(term[0]) or bool(trunc[0]):
                            steps = cfg.max_episode_steps
                            break

                ep_r = float(reward_fn(frames, max_r)) if reward_fn is not None else max_r
                group_rewards.append(ep_r)

            group_adv = compute_group_advantages(np.asarray(group_rewards, dtype=np.float32))

            # 2. Clipped GRPO + KL-anchor Blackhole ttml policy updates
            pg_losses, kl_losses = [], []
            n_trans = len(group_transitions)
            for _ep in range(cfg.update_epochs):
                perm = rng.permutation(n_trans)
                for start in range(0, n_trans, cfg.batch_size):
                    idx = perm[start : start + cfg.batch_size]
                    if len(idx) == 0:
                        continue
                    # Collate batch
                    b_obs = {
                        k: torch.cat([group_transitions[int(i)][0][k] for i in idx], dim=0)
                        for k in group_transitions[int(idx[0])][0]
                        if torch.is_tensor(group_transitions[int(idx[0])][0][k])
                    }
                    b_act = np.stack([group_transitions[int(i)][1] for i in idx], axis=0)
                    b_old = np.stack([group_transitions[int(i)][2] for i in idx], axis=0)
                    b_ref = np.stack([group_transitions[int(i)][3] for i in idx], axis=0)
                    b_adv = np.array([group_adv[group_transitions[int(i)][4]] for i in idx], dtype=np.float32)

                    inp = extract_act_inputs(pt_policy, b_obs, training=False)
                    opt.zero_grad()
                    mu_theta, _, _ = tt_model(
                        state=inp["state"],
                        env_state=inp["env_state"],
                        cam_features=inp["cam_features"],
                        cam_pos_embed=inp["cam_pos_embed"],
                        decoder_zeros=inp["decoder_zeros"],
                        enc_mask=inp["enc_mask"],
                        dec_self_mask=inp["dec_self_mask"],
                        dec_cross_mask=inp["dec_cross_mask"],
                        zero_latent=inp["zero_latent"],
                    )
                    loss, pg_v, kl_v = grpo_action_chunk_loss_ttml(
                        mu_theta,
                        ttml.autograd.Tensor.from_numpy(b_act[:, None, :, :], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                        ttml.autograd.Tensor.from_numpy(b_old[:, None, :, :], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                        ttml.autograd.Tensor.from_numpy(b_ref[:, None, :, :], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                        ttml.autograd.Tensor.from_numpy(b_adv.reshape(-1, 1, 1, 1), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                        action_std=cfg.action_std,
                        clip_eps=cfg.clip_eps,
                        kl_beta=cfg.kl_beta,
                    )
                    loss.backward(False)
                    ttml.autograd.AutoContext.get_instance().reset_graph()
                    if cfg.grad_clip_norm > 0:
                        ttml.core.clip_grad_norm(trainable, cfg.grad_clip_norm)
                    opt.step()
                    pg_losses.append(pg_v)
                    kl_losses.append(kl_v)

            iter_info = {
                "iter": it + 1,
                "mean_reward": float(np.mean(group_rewards)),
                "max_reward": float(np.max(group_rewards)),
                "group_rewards": [round(r, 4) for r in group_rewards],
                "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
                "kl_loss": float(np.mean(kl_losses)) if kl_losses else 0.0,
                "n_transitions": n_trans,
            }
            iter_logs.append(iter_info)
            print(f"[vla-grpo iter {it+1}/{cfg.num_iterations}] {iter_info}")

        if output_dir is not None:
            out_p = Path(output_dir) / "pretrained_model"
            out_p.mkdir(parents=True, exist_ok=True)
            tt_model.export_to_act_policy(pt_policy)
            pt_policy.save_pretrained(out_p)
            preprocessor.save_pretrained(out_p)
            postprocessor.save_pretrained(out_p)

        return {
            "iterations": iter_logs,
            "total_wall_s": time.perf_counter() - t_start,
            "output_dir": str(output_dir) if output_dir else None,
        }
    finally:
        for suite in envs.values():
            for ve in suite.values():
                ve.close()
        ttml.close_device_mesh()


def run_flow_or_diffusion_grpo_posttraining(
    checkpoint_path: str | Path,
    cfg: VLAGRPOConfig,
    *,
    reward_fn: Optional[Callable[[List[np.ndarray], float], float]] = None,
    output_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Multi-policy Blackhole Flow-GRPO / Denoising-GRPO for ``diffusion``, ``smolvla``, ``pi0``, and ``pi05``.

    Rolls out ``G`` stochastic trajectories per initial PushT seed on Blackhole, scores each
    episode (sim reward or Blackhole ``Robometer-4B``), computes group-relative advantages
    ``A_g``, and updates the Blackhole denoiser/VLA Action Expert via advantage-weighted
    clipped velocity/noise likelihood ratio + KL anchor to the frozen SFT reference velocity.
    """
    import ttml
    import ttnn
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.factory import make_env, make_env_config
    from lerobot.envs.utils import preprocess_observation
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.scripts.lerobot_eval import prepare_canonical_observation
    from lerobot.utils.constants import ACTION

    from tt_lerobot.serve.engines import attach_tt_inference

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)

    ckpt_str = str(checkpoint_path)
    p_cfg = PreTrainedConfig.from_pretrained(ckpt_str)
    p_cfg.device = "cpu"
    ptype = str(p_cfg.type)
    if ptype == "act":
        return run_act_pusht_grpo_posttraining(checkpoint_path, cfg, reward_fn=reward_fn, output_dir=output_dir)
    if ptype not in ("diffusion", "smolvla", "pi0", "pi05"):
        raise ValueError(f"Unsupported policy type {ptype!r} for Blackhole GRPO")

    pt_policy = get_policy_class(ptype).from_pretrained(ckpt_str, config=p_cfg).to("cpu").float().eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=pt_policy.config,
        pretrained_path=ckpt_str,
        preprocessor_overrides={"device_processor": {"device": "cpu"}},
    )

    env_cfg = make_env_config("pusht", episode_length=cfg.max_episode_steps)
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    vec_env = next(iter(next(iter(envs.values())).values()))

    ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
    try:
        # Build trainable Blackhole model + frozen SFT reference model for exact KL anchor
        if ptype == "diffusion":
            from tt_lerobot.models.diffusion_ttml import DiffusionTTMLConfig, DiffusionUnet1dTTML, extract_diffusion_inputs

            tt_cfg = DiffusionTTMLConfig.from_diffusion_policy(pt_policy)
            tt_model = DiffusionUnet1dTTML(tt_cfg)
            ref_model = DiffusionUnet1dTTML(tt_cfg)
            tt_model.load_from_diffusion_policy(pt_policy)
            ref_model.load_from_diffusion_policy(pt_policy)
            export_fn = lambda: tt_model.export_to_diffusion_policy(pt_policy)
            chunk_len = int(pt_policy.config.horizon)
            act_dim = int(pt_policy.config.action_feature.shape[0])
        elif ptype == "smolvla":
            from tt_lerobot.models.smolvla_ttml import SmolVLAFlowMatchingTTML, SmolVLATTMLConfig, extract_frozen_prefix_inputs

            tt_cfg = SmolVLATTMLConfig.from_smolvla_policy(pt_policy)
            tt_model = SmolVLAFlowMatchingTTML(tt_cfg)
            ref_model = SmolVLAFlowMatchingTTML(tt_cfg)
            tt_model.load_from_smolvla_policy(pt_policy)
            ref_model.load_from_smolvla_policy(pt_policy)
            export_fn = lambda: tt_model.export_to_smolvla_policy(pt_policy)
            chunk_len = int(pt_policy.config.chunk_size)
            act_dim = int(pt_policy.config.max_action_dim)
        elif ptype == "pi0":
            from tt_lerobot.models.pi0_ttml import PI0FlowMatchingTTML, PI0TTMLConfig, extract_pi0_inputs

            tt_cfg = PI0TTMLConfig.from_pi0_policy(pt_policy, train_expert_only=True, include_vlm_layers=True)
            tt_model = PI0FlowMatchingTTML(tt_cfg)
            ref_model = PI0FlowMatchingTTML(tt_cfg)
            tt_model.load_from_pi0_policy(pt_policy)
            ref_model.load_from_pi0_policy(pt_policy)
            export_fn = lambda: tt_model.export_to_pi0_policy(pt_policy)
            chunk_len = int(pt_policy.config.chunk_size)
            act_dim = int(pt_policy.config.max_action_dim)
        else:
            from tt_lerobot.models.pi05_ttml import PI05FlowMatchingTTML, PI05TTMLConfig, extract_pi05_inputs

            tt_cfg = PI05TTMLConfig.from_pi05_policy(pt_policy, train_expert_only=True, include_vlm_layers=True)
            tt_model = PI05FlowMatchingTTML(tt_cfg)
            ref_model = PI05FlowMatchingTTML(tt_cfg)
            tt_model.load_from_pi05_policy(pt_policy)
            ref_model.load_from_pi05_policy(pt_policy)
            export_fn = lambda: tt_model.export_to_pi05_policy(pt_policy)
            chunk_len = int(pt_policy.config.chunk_size)
            act_dim = int(pt_policy.config.max_action_dim)

        tt_model.train()
        ref_model.eval()
        for p in ref_model.parameters().values():
            p.set_requires_grad(False)

        trainable = tt_model.trainable_parameters()
        opt = ttml.optimizers.AdamW(
            trainable,
            ttml.optimizers.AdamWConfig.make(
                lr=cfg.lr, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True
            ),
        )

        # Attach Blackhole inference engine (updated from tt_model after each iteration!)
        attach_tt_inference(pt_policy, engine="ttml", use_tt_vision=False)

        def _forward_velocity(model, proc_batch_with_act, *, fixed_noise=None, fixed_t=None):
            if ptype == "diffusion":
                inp = extract_diffusion_inputs(pt_policy, proc_batch_with_act, eps=fixed_noise, timesteps=fixed_t, train_encoder=False)
                pred = model(inp["noisy_actions"], inp["timestep_sin_emb"], inp["global_cond"])
                return pred, inp["target"], inp["eps"], inp["timesteps"]
            if ptype == "smolvla":
                inp = extract_frozen_prefix_inputs(pt_policy, proc_batch_with_act, noise=fixed_noise, time=fixed_t)
                pred = model(
                    frozen_prefix_embs=inp["frozen_prefix_embs"], state=inp["state"],
                    noisy_actions=inp["noisy_actions"], time_emb=inp["time_emb"],
                    mask_joint=inp["mask_joint"], mask_prefix=inp["mask_prefix"], mask_cross=inp["mask_cross"],
                    cos_joint=inp["cos_joint"], sin_joint=inp["sin_joint"],
                    cos_prefix=inp["cos_prefix"], sin_prefix=inp["sin_prefix"],
                    cos_exp_local=inp["cos_exp_local"], sin_exp_local=inp["sin_exp_local"],
                    prefix_pad_tail=inp["prefix_pad_tail"],
                )
                return pred, inp["target_velocity"], inp["noise"], inp["time"]
            if ptype == "pi0":
                inp = extract_pi0_inputs(pt_policy, proc_batch_with_act, noise=fixed_noise, time=fixed_t)
                pred = model(
                    state=inp["state"], noisy_actions=inp["noisy_actions"],
                    time_emb_expanded=inp["time_emb_expanded"],
                    mask_suffix=inp["mask_suffix"], cos_exp=inp["cos_exp"], sin_exp=inp["sin_exp"],
                    prefix_embs=inp["prefix_embs"], mask_prefix=inp["mask_prefix"],
                    cos_prefix=inp["cos_prefix"], sin_prefix=inp["sin_prefix"],
                )
                return pred, inp["target_velocity"], fixed_noise, fixed_t
            inp = extract_pi05_inputs(pt_policy, proc_batch_with_act, noise=fixed_noise, time=fixed_t)
            pred = model(
                noisy_actions=inp["noisy_actions"], time_emb_sin=inp["time_emb_sin"],
                mask_action=inp["mask_action"], cos_exp=inp["cos_exp"], sin_exp=inp["sin_exp"],
                prefix_embs=inp["prefix_embs"], mask_prefix=inp["mask_prefix"],
                cos_prefix=inp["cos_prefix"], sin_prefix=inp["sin_prefix"],
            )
            return pred, inp["target_velocity"], inp["noise"], inp["time"]

        prep_obs = (
            prepare_canonical_observation
            if vec_env.metadata.get("canonical_observations", False)
            else preprocess_observation
        )
        iter_logs: List[Dict[str, Any]] = []
        t_start = time.perf_counter()

        for it in range(cfg.num_iterations):
            group_seed = int(cfg.seed + it * 100)
            group_rewards: List[float] = []
            # Each transition stores: (proc_obs_with_executed_chunk, v_old_np, v_ref_np, target_u_np, noise_t, time_t, group_idx)
            transitions: List[Tuple[Dict[str, torch.Tensor], np.ndarray, np.ndarray, np.ndarray, Any, Any, int]] = []

            for g in range(cfg.group_size):
                pt_policy.reset()
                raw_obs, _ = vec_env.reset(seed=[group_seed])
                frames: List[np.ndarray] = []
                max_r = 0.0
                steps = 0
                obs_hist: List[Dict[str, torch.Tensor]] = []
                while steps < cfg.max_episode_steps:
                    obs_t = prep_obs(raw_obs)
                    if "pixels" in raw_obs:
                        frames.append(np.asarray(raw_obs["pixels"][0]))
                    elif "observation.image" in raw_obs:
                        frames.append(np.asarray(raw_obs["observation.image"][0]))
                    if ptype in ("smolvla", "pi0", "pi05") and "task" not in obs_t:
                        obs_t["task"] = ["Push the T-shaped block onto the target outline"]
                    proc_obs = preprocessor(obs_t)
                    obs_hist.append(proc_obs)

                    with torch.no_grad():
                        if ptype == "diffusion":
                            from lerobot.utils.constants import OBS_IMAGES

                            n_obs = int(pt_policy.config.n_obs_steps)
                            win = obs_hist[-n_obs:]
                            while len(win) < n_obs:
                                win = [win[0]] + win
                            seq_obs = {k: torch.stack([w[k] for w in win], dim=1) for k in win[0] if torch.is_tensor(win[0][k])}
                            if pt_policy.config.image_features and OBS_IMAGES not in seq_obs:
                                seq_obs[OBS_IMAGES] = torch.stack([seq_obs[k] for k in pt_policy.config.image_features], dim=-4)
                            chunk_t = pt_policy.diffusion.generate_actions(seq_obs)
                            rec_obs = dict(seq_obs)
                        else:
                            chunk_t = pt_policy.predict_action_chunk(dict(proc_obs))
                            rec_obs = dict(proc_obs)

                    chunk_np = chunk_t.float().cpu().numpy()  # [1, T_out, A]
                    if chunk_np.shape[1] < chunk_len:
                        pad = np.repeat(chunk_np[:, -1:, :], chunk_len - chunk_np.shape[1], axis=1)
                        chunk_np = np.concatenate([chunk_np, pad], axis=1)
                    else:
                        chunk_np = chunk_np[:, :chunk_len, :]

                    eps = rng.normal(0.0, cfg.action_std, size=chunk_np.shape).astype(np.float32)
                    exec_chunk = chunk_np + eps  # [1, chunk_len, A_env]
                    rec_obs[ACTION] = torch.from_numpy(exec_chunk.copy())

                    # Snapshot v_old & v_ref at a sampled flow/diffusion timestep for exact Flow-GRPO ratio
                    with ttml.common.utils.no_grad():
                        v_old_tt, tgt_tt, n_s, t_s = _forward_velocity(tt_model, rec_obs)
                        v_ref_tt, _, _, _ = _forward_velocity(ref_model, rec_obs, fixed_noise=n_s, fixed_t=t_s)
                    v_old_np = v_old_tt.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
                    v_ref_np = v_ref_tt.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
                    tgt_np = tgt_tt.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
                    transitions.append((rec_obs, v_old_np, v_ref_np, tgt_np, n_s, t_s, g))

                    for k in range(min(cfg.n_action_steps, exec_chunk.shape[1])):
                        if steps >= cfg.max_episode_steps:
                            break
                        a_env = postprocessor(torch.from_numpy(exec_chunk[:, k, :])).cpu().numpy()
                        raw_obs, rew, term, trunc, _ = vec_env.step(a_env)
                        max_r = max(max_r, float(rew[0]))
                        steps += 1
                        if bool(term[0]) or bool(trunc[0]):
                            steps = cfg.max_episode_steps
                            break

                ep_r = float(reward_fn(frames, max_r)) if reward_fn is not None else max_r
                group_rewards.append(ep_r)

            group_adv = compute_group_advantages(np.asarray(group_rewards, dtype=np.float32))
            pg_losses, kl_losses = [], []
            n_trans = len(transitions)

            for _ep in range(cfg.update_epochs):
                perm = rng.permutation(n_trans)
                for idx in perm:
                    rec_obs, v_old_np, v_ref_np, tgt_np, n_s, t_s, g_i = transitions[int(idx)]
                    opt.zero_grad()
                    v_theta, _, _, _ = _forward_velocity(tt_model, rec_obs, fixed_noise=n_s, fixed_t=t_s)
                    loss, pg_v, kl_v = grpo_action_chunk_loss_ttml(
                        v_theta,
                        ttml.autograd.Tensor.from_numpy(tgt_np[None, None, :, :], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                        ttml.autograd.Tensor.from_numpy(v_old_np[None, None, :, :], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                        ttml.autograd.Tensor.from_numpy(v_ref_np[None, None, :, :], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                        ttml.autograd.Tensor.from_numpy(np.array([[[[float(group_adv[g_i])]]]], dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
                        action_std=cfg.action_std,
                        clip_eps=cfg.clip_eps,
                        kl_beta=cfg.kl_beta,
                    )
                    loss.backward(False)
                    ttml.autograd.AutoContext.get_instance().reset_graph()
                    if cfg.grad_clip_norm > 0:
                        ttml.core.clip_grad_norm(trainable, cfg.grad_clip_norm)
                    opt.step()
                    pg_losses.append(pg_v)
                    kl_losses.append(kl_v)

            # Sync updated weights back into inference policy for next iteration
            export_fn()
            attach_tt_inference(pt_policy, engine="ttml", use_tt_vision=False)

            iter_info = {
                "iter": it + 1,
                "policy_type": ptype,
                "mean_reward": float(np.mean(group_rewards)),
                "max_reward": float(np.max(group_rewards)),
                "group_rewards": [round(r, 4) for r in group_rewards],
                "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
                "kl_loss": float(np.mean(kl_losses)) if kl_losses else 0.0,
                "n_transitions": n_trans,
            }
            iter_logs.append(iter_info)
            print(f"[flow-grpo/{ptype} iter {it+1}/{cfg.num_iterations}] {iter_info}")

        if output_dir is not None:
            out_p = Path(output_dir) / "pretrained_model"
            out_p.mkdir(parents=True, exist_ok=True)
            export_fn()
            pt_policy.save_pretrained(out_p)
            preprocessor.save_pretrained(out_p)
            postprocessor.save_pretrained(out_p)

        return {
            "policy_type": ptype,
            "iterations": iter_logs,
            "total_wall_s": time.perf_counter() - t_start,
            "output_dir": str(output_dir) if output_dir else None,
        }
    finally:
        for suite in envs.values():
            for ve in suite.values():
                ve.close()
        ttml.close_device_mesh()
