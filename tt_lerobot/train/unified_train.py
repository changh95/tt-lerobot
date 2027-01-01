"""Upstream-identical ``tt-lerobot-train`` driven by unmodified ``TrainPipelineConfig``.

Accepts the **exact same CLI flags and YAML configs** as upstream ``lerobot-train``
(``@parser.wrap()`` over ``lerobot.configs.train.TrainPipelineConfig``):
  - ``--policy.type=<any of 27 ported policies>`` (or ``--policy.path=...``):
    Imitation/RL (``act``, ``diffusion``, ``vqbet``, ``multi_task_dit``, ``tdmpc``),
    VLAs (``smolvla``, ``pi0``, ``pi05``, ``pi0_fast``, ``fineart_vla``, ``xvla``, ``vla_jepa``,
    ``g05``, ``groot``, ``dm05``, ``evo1``, ``molmoact2``, ``eo1``, ``nat_vla``, ``wall_oss_05``,
    ``lingbot_vla_v2``), and WAMs (``lawam``, ``cosmos3_nano``, ``cosmos3_edge``, ``fastwam``,
    ``longwam``, ``lingbot_va``)
  - ``--dataset.repo_id=...``, ``--dataset.episodes=...``, ``--dataset.exclude_episodes=...``,
    ``--dataset.streaming=true``, ``--dataset.eval_split=0.1``, ``--dataset.image_transforms.enable=true``
  - ``--parallelism.dp_replicate=4`` (4-chip DDP) or ``--parallelism.dp_shard=4`` (4-chip FSDP)
  - ``--accelerator.gradient_accumulation.steps=2``,
    ``--accelerator.activation_checkpointing.mode=full``
  - ``--ema.type=constant|warmup|power`` (host-shadow float32 EMA)
  - ``--peft.method_type=LORA --peft.r=8 --peft.lora_alpha=16``
  - ``--sample_weighting.score_name=robometer --sample_weighting.kappa=0.01`` (RABC)
  - ``--env.type=pusht|libero --env_eval_freq=1000 --eval.n_episodes=10`` (inline sim eval + ``best_model/``)
  - ``--eval_steps=20`` (periodic validation loss on ``dataset.eval_split``)
  - ``--save_freq=500 --resume=true --checkpoint_path=...`` (exact DDP & FSDP resume)
  - ``--save_checkpoint_to_hub=true --policy.repo_id=user/model``
  - ``--trackio.enable=true --trackio.project=...`` + structured ``metrics.jsonl``

For backward compatibility, legacy ``tt-lerobot-train`` invocations using SmolVLA-only flags
(``--chips``, ``--lora_rank``, ``--cache_vision``, ``--rabc_score_name``, ``--no_save``) without
``--policy.type`` automatically route to ``smolvla_trainer.main()``.
"""

import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import FeatureType
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.processor import rename_stats
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE
from lerobot.utils.feature_utils import dataset_to_policy_features
from lerobot.utils.import_utils import register_third_party_plugins

from tt_lerobot.train.optim_factory import TTUpstreamLRScheduler, build_tt_optimizer
from tt_lerobot.train.train_utils import (
    MetricsLogger,
    TTParameterEMA,
    build_lerobot_dataset,
    build_rabc_weighter,
    load_training_state,
    make_infinite_dataloader,
    push_checkpoint_to_hub,
    run_inline_sim_eval,
    save_training_state,
    split_train_eval_episodes,
)

SUPPORTED_TT_POLICIES = (
    # Imitation & Model-Based RL (5)
    "act",
    "diffusion",
    "vqbet",
    "multi_task_dit",
    "tdmpc",
    # VLAs (16)
    "smolvla",
    "pi0",
    "pi05",
    "pi0_fast",
    "fineart_vla",
    "xvla",
    "vla_jepa",
    "g05",
    "groot",
    "dm05",
    "evo1",
    "molmoact2",
    "eo1",
    "nat_vla",
    "wall_oss_05",
    "lingbot_vla_v2",
    # WAMs (6)
    "lawam",
    "cosmos3_nano",
    "cosmos3_edge",
    "fastwam",
    "longwam",
    "lingbot_va",
)

_LEGACY_SMOLVLA_FLAGS = frozenset(
    {
        "--chips",
        "--lora_rank",
        "--lora_alpha",
        "--cache_vision",
        "--cache_file",
        "--max_cached_samples",
        "--rabc_score_name",
        "--rabc_signal",
        "--rabc_kappa",
        "--no_save",
        "--no_verify_export",
        "--no_tt_vision",
        "--empty_cameras",
        "--grad_accum_steps",
        "--log_interval",
        "--log_jsonl",
    }
)


def _is_legacy_smolvla_cli(argv: List[str]) -> bool:
    has_policy_type = any(a.startswith("--policy.type") or a == "--policy.type" for a in argv)
    if has_policy_type:
        return False
    return any(a.split("=")[0] in _LEGACY_SMOLVLA_FLAGS for a in argv)


def _cosine_lr(step: int, total_steps: int, base_lr: float, min_lr: float, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return base_lr
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _resolve_topology(cfg: TrainPipelineConfig) -> Tuple[int, bool]:
    """Infer ``(chips, use_fsdp)`` from upstream ``ParallelismConfig`` + ``TT_VISIBLE_DEVICES``."""
    par = cfg.parallelism
    if par.dp_shard > 1:
        return int(par.dp_shard), True
    if par.dp_shard == -1:
        vis = os.environ.get("TT_VISIBLE_DEVICES")
        n = len([x for x in vis.split(",") if x.strip()]) if vis else 4
        return n, True
    if par.dp_replicate > 1:
        return int(par.dp_replicate), False
    # Check env fallback when user sourced `scripts/tt_env.sh 4chip` without explicit parallelism flag
    env_chips = os.environ.get("TT_LEROBOT_CHIPS")
    if env_chips:
        return int(env_chips), False
    return 1, False


def _resolve_lr_and_optim(cfg: TrainPipelineConfig, policy_cfg: Any) -> Tuple[float, float, int, float, float]:
    """Extract ``(lr, min_lr, warmup_steps, weight_decay, grad_clip_norm)`` from upstream config."""
    opt_cfg = cfg.optimizer
    sched_cfg = cfg.scheduler
    lr = float(getattr(opt_cfg, "lr", None) or getattr(policy_cfg, "optimizer_lr", 1e-4))
    wd = float(getattr(opt_cfg, "weight_decay", None) or getattr(policy_cfg, "optimizer_weight_decay", 1e-4))
    grad_clip = float(getattr(opt_cfg, "grad_clip_norm", 10.0))
    warmup = int(getattr(sched_cfg, "num_warmup_steps", None) or getattr(policy_cfg, "scheduler_warmup_steps", 0) or 0)
    min_lr = float(getattr(sched_cfg, "decay_lr", None) or lr * 0.1)
    return lr, min_lr, warmup, wd, grad_clip


def _compute_delta_timestamps(policy_cfg: Any, ds_meta: LeRobotDatasetMetadata, rename_map: Dict[str, str]) -> Dict[str, list[float]]:
    """Build exact upstream ``delta_timestamps`` for any policy type."""
    fps = float(ds_meta.fps)
    inv_rename = {v: k for k, v in rename_map.items()}
    ptype = policy_cfg.type
    dt: Dict[str, list[float]] = {}

    if ptype in (
        "act",
        "smolvla",
        "pi0",
        "pi05",
        "pi0_fast",
        "fineart_vla",
        "xvla",
        "vla_jepa",
        "g05",
        "groot",
        "dm05",
        "evo1",
        "molmoact2",
        "eo1",
        "nat_vla",
        "wall_oss_05",
        "lingbot_vla_v2",
        "lawam",
    ):
        chunk = int(getattr(policy_cfg, "chunk_size", getattr(policy_cfg, "action_horizon", 50)))
        dt[ACTION] = [i / fps for i in range(chunk)]
        return dt

    if ptype in ("cosmos3_nano", "cosmos3_edge", "fastwam", "longwam", "lingbot_va"):
        obs_idx = getattr(policy_cfg, "observation_delta_indices", None)
        act_idx = getattr(policy_cfg, "action_delta_indices", None)
        if obs_idx:
            obs_ts = [i / fps for i in obs_idx]
            for feat_key in (policy_cfg.input_features or {}):
                src_key = inv_rename.get(feat_key, feat_key)
                if src_key in ds_meta.features:
                    dt[src_key] = obs_ts
        if act_idx:
            dt[ACTION] = [i / fps for i in act_idx]
        else:
            chunk = int(getattr(policy_cfg, "chunk_size", getattr(policy_cfg, "action_horizon", 16)))
            dt[ACTION] = [i / fps for i in range(chunk)]
        return dt

    if ptype in ("diffusion", "multi_task_dit"):
        n_obs = int(getattr(policy_cfg, "n_obs_steps", 2))
        horizon = int(getattr(policy_cfg, "horizon", 16))
        obs_ts = [i / fps for i in range(1 - n_obs, 1)]
        for feat_key in (policy_cfg.input_features or {}):
            src_key = inv_rename.get(feat_key, feat_key)
            if src_key in ds_meta.features:
                dt[src_key] = obs_ts
        dt[ACTION] = [i / fps for i in range(1 - n_obs, 1 - n_obs + horizon)]
        return dt

    if ptype == "vqbet":
        n_obs = int(policy_cfg.n_obs_steps)
        n_act = n_obs + int(policy_cfg.n_action_pred_token) + int(policy_cfg.action_chunk_size) - 2
        obs_ts = [i / fps for i in range(1 - n_obs, 1)]
        for feat_key in (policy_cfg.input_features or {}):
            src_key = inv_rename.get(feat_key, feat_key)
            if src_key in ds_meta.features:
                dt[src_key] = obs_ts
        dt[ACTION] = [i / fps for i in range(1 - n_obs, 1 - n_obs + n_act)]
        return dt

    if ptype == "tdmpc":
        from lerobot.utils.constants import REWARD

        horizon = int(getattr(policy_cfg, "horizon", 5))
        obs_ts = [i / fps for i in range(horizon + 1)]
        act_ts = [i / fps for i in range(horizon)]
        for feat_key in (policy_cfg.input_features or {}):
            src_key = inv_rename.get(feat_key, feat_key)
            if src_key in ds_meta.features:
                dt[src_key] = obs_ts
        dt[ACTION] = act_ts
        if REWARD in ds_meta.features:
            dt[REWARD] = act_ts
        return dt

    return {ACTION: [i / fps for i in range(int(getattr(policy_cfg, "chunk_size", 1)))]}


def _ensure_quantile_stats_if_needed(stats: Dict[str, Any], dataset: Any, rename_map: Dict[str, str], policy_cfg: Any) -> Dict[str, Any]:
    """Ensure q01/q99 stats exist for policies using QUANTILES normalization (pi05 / fineart_vla)."""
    from lerobot.configs.types import NormalizationMode

    norm_map = getattr(policy_cfg, "normalization_mapping", {}) or {}
    if NormalizationMode.QUANTILES not in norm_map.values():
        return stats
    inv_rename = {v: k for k, v in rename_map.items()}
    augmented = {k: dict(v) for k, v in stats.items()}
    hf_ds = getattr(dataset, "hf_dataset", None)
    for key in (OBS_STATE, ACTION):
        if key not in augmented or ("q01" in augmented[key] and "q99" in augmented[key]):
            continue
        src_key = inv_rename.get(key, key)
        if hf_ds is not None and src_key in hf_ds.column_names:
            arr = np.asarray(hf_ds[src_key], dtype=np.float32)
            augmented[key]["q01"] = np.quantile(arr, 0.01, axis=0).astype(np.float32)
            augmented[key]["q99"] = np.quantile(arr, 0.99, axis=0).astype(np.float32)
        elif "min" in augmented[key] and "max" in augmented[key]:
            augmented[key]["q01"] = np.asarray(augmented[key]["min"], dtype=np.float32)
            augmented[key]["q99"] = np.asarray(augmented[key]["max"], dtype=np.float32)
    return augmented


class _PolicyTrainingAdapter:
    """Thin per-policy bridge exposing a uniform step/eval/export interface to the unified trainer."""

    def __init__(
        self,
        pt_policy: Any,
        tt_model: Any,
        run_model: Any,
        *,
        forward_and_loss: Callable[[Dict[str, torch.Tensor], Optional[np.ndarray], bool], Tuple[Any, Dict[str, float], Optional[Callable[[], None]]]],
        export_fn: Callable[[], None],
        host_params: Optional[Dict[str, torch.nn.Parameter]] = None,
        host_opt: Optional[torch.optim.Optimizer] = None,
        cleanup_fn: Optional[Callable[[], None]] = None,
        post_step_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        self.pt_policy = pt_policy
        self.tt_model = tt_model
        self.run_model = run_model
        self.forward_and_loss = forward_and_loss
        self.export_fn = export_fn
        self.host_params = host_params or {}
        self.host_opt = host_opt
        self.cleanup_fn = cleanup_fn
        self.post_step_fn = post_step_fn


def _build_adapter(
    cfg: TrainPipelineConfig,
    pt_policy: Any,
    *,
    chips: int,
    use_fsdp: bool,
    dp_mapper: Any,
    loss_composer: Any,
    grad_composer: Any,
    dev: Any,
    lr: float,
    weight_decay: float,
) -> _PolicyTrainingAdapter:
    import ttml
    import ttnn
    from tt_lerobot.models.model_utils import apply_fsdp_to_model, inject_lora_to_model
    from tt_lerobot.ops.losses import masked_mse_loss

    ptype = pt_policy.config.type
    ac_mode = getattr(cfg.accelerator.activation_checkpointing, "mode", "none")
    mem_eff = str(getattr(ac_mode, "value", ac_mode)).lower() != "none"
    peft_cfg = cfg.peft
    lora_rank = int(getattr(peft_cfg, "r", 0)) if peft_cfg is not None else 0
    lora_alpha = float(getattr(peft_cfg, "lora_alpha", 16.0)) if peft_cfg is not None else 16.0
    use_tt_vision = os.environ.get("TT_NO_TT_VISION", "0") != "1"

    def _finalize_model(tt_model: Any) -> Any:
        run_m = inject_lora_to_model(tt_model, ptype, rank=lora_rank, alpha=lora_alpha) if lora_rank > 0 else tt_model
        if use_fsdp:
            n_sharded = apply_fsdp_to_model(tt_model, mesh_axis="fsdp", reshard_after_forward=True)
            print(f"[tt-lerobot-train] FSDP sharded {n_sharded} submodule(s) on {ptype}")
        run_m.train()
        return run_m

    if ptype == "act":
        from tt_lerobot.models.act_ttml import (
            ACTTTML,
            ACTTTMLConfig,
            act_total_loss,
            backward_act_backbone,
            extract_act_inputs,
        )

        train_bb = os.environ.get("TT_TRAIN_BACKBONE", "1") != "0" and bool(pt_policy.config.image_features) and lora_rank == 0
        tt_model = ACTTTML(ACTTTMLConfig.from_act_policy(pt_policy))
        tt_model.load_from_act_policy(pt_policy)
        run_model = _finalize_model(tt_model)
        host_params: Dict[str, torch.nn.Parameter] = {}
        host_opt = None
        if train_bb:
            pt_policy.model.backbone.train()
            host_params = {n: p for n, p in pt_policy.model.backbone.named_parameters() if p.requires_grad}
            bb_lr = float(getattr(pt_policy.config, "optimizer_lr_backbone", lr * 0.25))
            host_opt = torch.optim.AdamW(list(host_params.values()), lr=bb_lr, weight_decay=weight_decay)

        def _step(proc_batch, sw, is_train):
            inp = extract_act_inputs(
                pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw,
                training=True, train_backbone=(train_bb and is_train),
            )
            ah, mu, lsv = run_model(
                state=inp["state"], env_state=inp["env_state"],
                cam_features=inp["cam_features"], cam_pos_embed=inp["cam_pos_embed"],
                decoder_zeros=inp["decoder_zeros"], enc_mask=inp["enc_mask"],
                dec_self_mask=inp["dec_self_mask"], dec_cross_mask=inp["dec_cross_mask"],
                actions=inp["actions"], vae_mask=inp["vae_mask"],
                latent_eps=inp["latent_eps"], zero_latent=inp["zero_latent"],
            )
            tot, l1, kld = act_total_loss(
                ah, inp["actions"], inp["loss_mask"],
                inp["valid_count_per_shard"],
                mu, lsv,
                latent_dim=int(pt_policy.config.latent_dim),
                kl_weight=float(pt_policy.config.kl_weight),
            )
            def _scalar(t):
                if loss_composer is not None:
                    return float(np.mean(t.to_numpy(ttnn.DataType.FLOAT32, composer=loss_composer).reshape(-1)))
                return float(t.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])

            metrics = {"l1_loss": _scalar(l1)}
            if kld is not None:
                metrics["kld_loss"] = _scalar(kld)
            bwd_hook = (
                (lambda: backward_act_backbone(inp["cam_features"], inp["pt_fmaps"], chips=chips, grad_composer=grad_composer))
                if (train_bb and is_train and inp.get("pt_fmaps"))
                else None
            )
            return tot, metrics, bwd_hook

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_act_policy(pt_policy),
            host_params=host_params, host_opt=host_opt,
        )

    if ptype == "diffusion":
        from tt_lerobot.models.diffusion_ttml import (
            DiffusionTTMLConfig,
            DiffusionUnet1dTTML,
            backward_diffusion_encoder,
            extract_diffusion_inputs,
        )

        train_enc = bool(pt_policy.config.image_features) and lora_rank == 0
        tt_model = DiffusionUnet1dTTML(DiffusionTTMLConfig.from_diffusion_policy(pt_policy))
        tt_model.load_from_diffusion_policy(pt_policy)
        run_model = _finalize_model(tt_model)
        host_params = {}
        host_opt = None
        if train_enc:
            pt_policy.diffusion.rgb_encoder.train()
            host_params = {n: p for n, p in pt_policy.diffusion.rgb_encoder.named_parameters() if p.requires_grad}
            host_opt = torch.optim.AdamW(list(host_params.values()), lr=lr, weight_decay=weight_decay)

        def _step(proc_batch, sw, is_train):
            inp = extract_diffusion_inputs(
                pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw,
                train_encoder=(train_enc and is_train),
            )
            pred = run_model(inp["noisy_actions"], inp["timestep_sin_emb"], inp["global_cond"])
            loss = masked_mse_loss(pred, inp["target"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
            bwd_hook = (
                (lambda: backward_diffusion_encoder(inp["global_cond"], inp["global_cond_pt"], chips=chips, grad_composer=grad_composer))
                if (train_enc and is_train and inp.get("global_cond_pt") is not None)
                else None
            )
            return loss, {}, bwd_hook

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_diffusion_policy(pt_policy),
            host_params=host_params, host_opt=host_opt,
        )

    if ptype == "smolvla":
        from tt_lerobot.models.siglip_ttnn import SigLIPVisionTTNN
        from tt_lerobot.models.smolvla_ttml import (
            SmolVLAFlowMatchingTTML,
            SmolVLATTMLConfig,
            extract_frozen_prefix_inputs,
        )

        tt_vis = SigLIPVisionTTNN.from_smolvla_policy(pt_policy, device=dev) if use_tt_vision else None
        orig_ei = None
        if tt_vis is not None:
            orig_ei = pt_policy.model.vlm_with_expert.embed_image
            pt_policy.model.vlm_with_expert.embed_image = lambda _img, _tv=tt_vis, **kw: _tv(_img).to(dtype=_img.dtype)

        tt_model = SmolVLAFlowMatchingTTML(SmolVLATTMLConfig.from_smolvla_policy(pt_policy))
        tt_model.load_from_smolvla_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _step(proc_batch, sw, is_train):
            inp = extract_frozen_prefix_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            v_pred = run_model(
                frozen_prefix_embs=inp["frozen_prefix_embs"], state=inp["state"],
                noisy_actions=inp["noisy_actions"], time_emb=inp["time_emb"],
                mask_joint=inp["mask_joint"], mask_prefix=inp["mask_prefix"],
                mask_cross=inp["mask_cross"],
                cos_joint=inp["cos_joint"], sin_joint=inp["sin_joint"],
                cos_prefix=inp["cos_prefix"], sin_prefix=inp["sin_prefix"],
                cos_exp_local=inp["cos_exp_local"], sin_exp_local=inp["sin_exp_local"],
                prefix_pad_tail=inp["prefix_pad_tail"],
            )
            loss = masked_mse_loss(v_pred, inp["target_velocity"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
            return loss, {}, None

        def _cleanup():
            if orig_ei is not None:
                pt_policy.model.vlm_with_expert.embed_image = orig_ei
            if tt_vis is not None:
                tt_vis.deallocate()

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_smolvla_policy(pt_policy),
            cleanup_fn=_cleanup,
        )

    if ptype == "pi05":
        from tt_lerobot.models.pi05_ttml import PI05FlowMatchingTTML, PI05TTMLConfig, extract_pi05_inputs
        from tt_lerobot.models.siglip_ttnn import SigLIPVisionTTNN

        tt_vis = SigLIPVisionTTNN.from_pi05_policy(pt_policy, device=dev) if use_tt_vision else None
        orig_ei = None
        if tt_vis is not None:
            orig_ei = pt_policy.model.paligemma_with_expert.embed_image
            pt_policy.model.paligemma_with_expert.embed_image = lambda _img, _tv=tt_vis, **kw: _tv(_img).to(dtype=_img.dtype)

        train_expert_only = bool(getattr(pt_policy.config, "train_expert_only", True)) if lora_rank == 0 else True
        tt_cfg = PI05TTMLConfig.from_pi05_policy(
            pt_policy,
            train_expert_only=train_expert_only,
            include_vlm_layers=True,
            runner_type="memory_efficient" if mem_eff else "default",
        )
        tt_model = PI05FlowMatchingTTML(tt_cfg)
        tt_model.load_from_pi05_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _step(proc_batch, sw, is_train):
            inp = extract_pi05_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            v_pred = run_model(
                noisy_actions=inp["noisy_actions"], time_emb_sin=inp["time_emb_sin"],
                mask_action=inp["mask_action"], cos_exp=inp["cos_exp"], sin_exp=inp["sin_exp"],
                prefix_embs=inp["prefix_embs"], mask_prefix=inp["mask_prefix"],
                cos_prefix=inp["cos_prefix"], sin_prefix=inp["sin_prefix"],
            )
            loss = masked_mse_loss(v_pred, inp["target_velocity"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
            return loss, {}, None

        def _cleanup():
            if orig_ei is not None:
                pt_policy.model.paligemma_with_expert.embed_image = orig_ei
            if tt_vis is not None:
                tt_vis.deallocate()

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_pi05_policy(pt_policy),
            cleanup_fn=_cleanup,
        )

    if ptype == "pi0":
        from tt_lerobot.models.pi0_ttml import PI0FlowMatchingTTML, PI0TTMLConfig, extract_pi0_inputs
        from tt_lerobot.models.siglip_ttnn import SigLIPVisionTTNN

        tt_vis = SigLIPVisionTTNN.from_pi05_policy(pt_policy, device=dev) if use_tt_vision else None
        orig_ei = None
        if tt_vis is not None:
            orig_ei = pt_policy.model.paligemma_with_expert.embed_image
            pt_policy.model.paligemma_with_expert.embed_image = lambda _img, _tv=tt_vis, **kw: _tv(_img).to(dtype=_img.dtype)

        tt_cfg = PI0TTMLConfig.from_pi0_policy(pt_policy, train_expert_only=True, include_vlm_layers=True)
        tt_model = PI0FlowMatchingTTML(tt_cfg)
        tt_model.load_from_pi0_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _step(proc_batch, sw, is_train):
            inp = extract_pi0_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            v_pred = run_model(
                state=inp["state"], noisy_actions=inp["noisy_actions"],
                time_emb_expanded=inp["time_emb_expanded"],
                mask_suffix=inp["mask_suffix"], cos_exp=inp["cos_exp"], sin_exp=inp["sin_exp"],
                prefix_embs=inp["prefix_embs"], mask_prefix=inp["mask_prefix"],
                cos_prefix=inp["cos_prefix"], sin_prefix=inp["sin_prefix"],
            )
            loss = masked_mse_loss(v_pred, inp["target_velocity"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
            return loss, {}, None

        def _cleanup():
            if orig_ei is not None:
                pt_policy.model.paligemma_with_expert.embed_image = orig_ei
            if tt_vis is not None:
                tt_vis.deallocate()

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_pi0_policy(pt_policy),
            cleanup_fn=_cleanup,
        )

    if ptype == "vqbet":
        from tt_lerobot.models.vqbet_ttml import (
            VQBeTTTML,
            VQBeTTTMLConfig,
            backward_vqbet_host,
            extract_vqbet_inputs,
            vqbet_gpt_loss_ttml,
        )

        tt_model = VQBeTTTML(VQBeTTTMLConfig.from_vqbet_policy(pt_policy))
        tt_model.load_from_vqbet_policy(pt_policy)
        run_model = _finalize_model(tt_model)
        pt_policy.vqbet.train()
        host_params = {
            n: p
            for n, p in pt_policy.vqbet.named_parameters()
            if p.requires_grad and not n.startswith("policy.")
        }
        host_opt = torch.optim.AdamW(list(host_params.values()), lr=lr, weight_decay=weight_decay) if host_params else None

        def _step(proc_batch, sw, is_train):
            inp = extract_vqbet_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, training=is_train)
            gpt_out = run_model(inp["input_tokens"], inp["causal_mask"])
            loss, metrics, bwd_hook = vqbet_gpt_loss_ttml(
                pt_policy, gpt_out, inp, chips=chips, grad_composer=grad_composer, is_train=is_train
            )
            return loss, metrics, (lambda: backward_vqbet_host(inp, bwd_hook)) if (is_train and bwd_hook is not None) else None

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_vqbet_policy(pt_policy),
            host_params=host_params, host_opt=host_opt,
        )

    if ptype == "multi_task_dit":
        from tt_lerobot.models.dit_ttml import (
            MultiTaskDiTTTML,
            MultiTaskDiTTTMLConfig,
            backward_dit_encoder,
            extract_dit_inputs,
        )

        tt_model = MultiTaskDiTTTML(MultiTaskDiTTTMLConfig.from_dit_policy(pt_policy))
        tt_model.load_from_dit_policy(pt_policy)
        run_model = _finalize_model(tt_model)
        host_params = {
            n: p for n, p in pt_policy.observation_encoder.named_parameters() if p.requires_grad
        }
        host_opt = torch.optim.AdamW(list(host_params.values()), lr=lr * 0.1, weight_decay=weight_decay) if (host_params and lora_rank == 0) else None

        def _step(proc_batch, sw, is_train):
            inp = extract_dit_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw, train_encoder=(is_train and host_opt is not None))
            pred = run_model(inp["noisy_actions"], inp["timestep_emb"], inp["cond_vec"], inp["cos"], inp["sin"])
            loss = masked_mse_loss(pred, inp["target"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
            bwd_hook = (
                (lambda: backward_dit_encoder(inp["cond_vec"], inp["pt_cond_vec"], chips=chips, grad_composer=grad_composer))
                if (is_train and inp.get("pt_cond_vec") is not None)
                else None
            )
            return loss, {}, bwd_hook

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_dit_policy(pt_policy),
            host_params=host_params, host_opt=host_opt,
        )

    if ptype == "tdmpc":
        from tt_lerobot.models.tdmpc_ttml import (
            TDMPCTOLDTTML,
            TDMPCTOLDTTMLConfig,
            compute_tdmpc_loss,
        )

        tt_model = TDMPCTOLDTTML(TDMPCTOLDTTMLConfig.from_tdmpc_policy(pt_policy), include_target=True)
        tt_model.load_from_tdmpc_policy(pt_policy)
        run_model = _finalize_model(tt_model)
        host_params = {}
        host_opt = None
        if pt_policy.config.image_features and lora_rank == 0:
            conv_stem = pt_policy.model._encoder.image_enc_layers[:9]
            conv_stem.train()
            host_params = {f"image_conv.{n}": p for n, p in conv_stem.named_parameters() if p.requires_grad}
            host_opt = torch.optim.AdamW(list(host_params.values()), lr=lr, weight_decay=weight_decay)

        def _step(proc_batch, sw, is_train):
            return compute_tdmpc_loss(
                tt_model,
                pt_policy,
                proc_batch,
                dp_mapper=dp_mapper,
                chips=chips,
                grad_composer=grad_composer,
                sample_weights=sw,
                is_train=is_train,
            )

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_tdmpc_policy(pt_policy),
            host_params=host_params, host_opt=host_opt,
            post_step_fn=lambda: tt_model.update_target_ema(pt_policy=pt_policy),
        )

    if ptype == "fineart_vla":
        from tt_lerobot.models.joint_vla_ttml import (
            JointTextActionVLATTML,
            JointVLATTMLConfig,
            extract_fineart_text_targets,
        )
        from tt_lerobot.models.pi05_ttml import PI05FlowMatchingTTML, PI05TTMLConfig, extract_pi05_inputs
        from tt_lerobot.models.siglip_ttnn import SigLIPVisionTTNN

        tt_vis = SigLIPVisionTTNN.from_pi05_policy(pt_policy, device=dev) if use_tt_vision else None
        orig_ei = None
        if tt_vis is not None:
            orig_ei = pt_policy.model.paligemma_with_expert.embed_image
            pt_policy.model.paligemma_with_expert.embed_image = lambda _img, _tv=tt_vis, **kw: _tv(_img).to(dtype=_img.dtype)

        text_w = float(getattr(pt_policy.config, "text_loss_weight", 0.0))
        flow_w = float(getattr(pt_policy.config, "flow_loss_weight", 1.0))
        train_expert_only = bool(getattr(pt_policy.config, "train_expert_only", False)) if lora_rank == 0 else True
        use_joint_text = text_w > 0.0 and (not train_expert_only or lora_rank > 0)

        tt_cfg = PI05TTMLConfig.from_pi05_policy(
            pt_policy,
            train_expert_only=train_expert_only,
            include_vlm_layers=True,
            runner_type="memory_efficient" if mem_eff else "default",
        )
        if use_joint_text:
            lm_head = pt_policy.model.paligemma_with_expert.paligemma.lm_head
            j_cfg = JointVLATTMLConfig(
                pi05=tt_cfg,
                vocab_size=int(lm_head.weight.shape[0]),
                flow_loss_weight=flow_w,
                text_loss_weight=text_w,
            )
            tt_model = JointTextActionVLATTML(j_cfg)
            tt_model.load_from_fineart_or_pi05_policy(pt_policy)
        else:
            tt_model = PI05FlowMatchingTTML(tt_cfg)
            tt_model.load_from_pi05_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _scalar(t):
            if loss_composer is not None:
                return float(np.mean(t.to_numpy(ttnn.DataType.FLOAT32, composer=loss_composer).reshape(-1)))
            return float(t.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])

        def _step(proc_batch, sw, is_train):
            inp = extract_pi05_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            if use_joint_text:
                seq_p = int(inp["prefix_embs"].shape()[2])
                txt_info = extract_fineart_text_targets(proc_batch, seq_p, dp_mapper=dp_mapper, dp_size=chips)
                if txt_info is not None:
                    t_start, t_end, t_targets, t_mask, t_valid = txt_info
                    v_pred, t_logits = tt_model.forward_joint(
                        noisy_actions=inp["noisy_actions"],
                        time_emb_sin=inp["time_emb_sin"],
                        mask_action=inp["mask_action"],
                        cos_exp=inp["cos_exp"],
                        sin_exp=inp["sin_exp"],
                        prefix_embs=inp["prefix_embs"],
                        mask_prefix=inp["mask_prefix"],
                        cos_prefix=inp["cos_prefix"],
                        sin_prefix=inp["sin_prefix"],
                        text_slice_start=t_start,
                        text_slice_end=t_end,
                    )
                    total, fl, tl = tt_model.compute_joint_loss(
                        v_pred, inp["target_velocity"], inp["loss_mask"], inp["valid_count_per_shard"],
                        t_logits, t_targets, t_mask, t_valid,
                    )
                    return total, {"flow_loss": _scalar(fl), "text_loss": _scalar(tl)}, None
            v_pred = run_model(
                noisy_actions=inp["noisy_actions"], time_emb_sin=inp["time_emb_sin"],
                mask_action=inp["mask_action"], cos_exp=inp["cos_exp"], sin_exp=inp["sin_exp"],
                prefix_embs=inp["prefix_embs"], mask_prefix=inp["mask_prefix"],
                cos_prefix=inp["cos_prefix"], sin_prefix=inp["sin_prefix"],
            )
            loss = masked_mse_loss(v_pred, inp["target_velocity"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
            return loss, {}, None

        def _cleanup():
            if orig_ei is not None:
                pt_policy.model.paligemma_with_expert.embed_image = orig_ei
            if tt_vis is not None:
                tt_vis.deallocate()

        export_fn = (
            (lambda: tt_model.export_vlm_head_to_policy(pt_policy))
            if use_joint_text
            else (lambda: tt_model.export_to_pi05_policy(pt_policy))
        )
        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=export_fn,
            cleanup_fn=_cleanup,
        )

    if ptype == "xvla":
        from tt_lerobot.models.xvla_ttml import XVLASoftTransformerTTML, XVLATTMLConfig, extract_xvla_inputs

        domain_id = int(os.environ.get("TT_XVLA_DOMAIN_ID", "0"))
        tt_model = XVLASoftTransformerTTML(XVLATTMLConfig.from_xvla_policy(pt_policy, domain_id=domain_id))
        tt_model.load_from_xvla_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _step(proc_batch, sw, is_train):
            inp = extract_xvla_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            pred = run_model(
                inp["action_tokens"], inp["vlm_features"], inp["aux_visual_inputs"],
                inp["full_mask"], num_actions=inp["num_actions"],
            )
            loss = masked_mse_loss(pred, inp["target_action"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
            return loss, {}, None

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_xvla_policy(pt_policy),
        )

    if ptype == "vla_jepa":
        from tt_lerobot.models.vla_jepa_ttml import VLAJEPADiTTTML, VLAJEPATTMLConfig, extract_vla_jepa_inputs

        tt_model = VLAJEPADiTTTML(VLAJEPATTMLConfig.from_vla_jepa_policy(pt_policy))
        tt_model.load_from_vla_jepa_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _step(proc_batch, sw, is_train):
            inp = extract_vla_jepa_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            pred = run_model(
                inp["noisy_actions"], inp["act_time_sin"], inp["dit_time_proj"],
                inp["conditioning_tokens"], inp["cross_mask"], inp["self_mask"],
                state=inp["state"],
            )
            loss = masked_mse_loss(pred, inp["target_velocity"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
            return loss, {}, None

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_vla_jepa_policy(pt_policy),
        )

    if ptype == "g05":
        from tt_lerobot.models.g05_ttml import G05ActionExpertTTML, G05TTMLConfig, extract_g05_inputs

        tt_model = G05ActionExpertTTML(G05TTMLConfig.from_g05_policy(pt_policy))
        tt_model.load_from_g05_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _step(proc_batch, sw, is_train):
            inp = extract_g05_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            pred = run_model(
                inp["noisy_actions"], inp["time_emb_sin"], inp["prefix_kv"],
                inp["attn_masks"], inp["cos"], inp["sin"],
            )
            loss = masked_mse_loss(pred, inp["target_velocity"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
            if abs(inp["fm_weight"] - 1.0) > 1e-6:
                loss = ttml.ops.binary.mul(loss, float(inp["fm_weight"]))
            return loss, {}, None

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_g05_policy(pt_policy),
        )

    if ptype == "groot":
        from tt_lerobot.models.groot_ttml import GR00TN17ActionHeadTTML, GR00TTTMLConfig, extract_groot_inputs

        emb_id = int(os.environ.get("TT_GROOT_EMBODIMENT_ID", "0"))
        tt_model = GR00TN17ActionHeadTTML(GR00TTTMLConfig.from_groot_policy(pt_policy, embodiment_id=emb_id))
        tt_model.load_from_groot_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _step(proc_batch, sw, is_train):
            inp = extract_groot_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            pred = run_model(
                inp["backbone_features"], inp["state"], inp["noisy_actions"],
                inp["act_time_sin"], inp["dit_time_proj"],
                inp["vl_sa_mask"], inp["img_cross_mask"], inp["txt_cross_mask"], inp["self_mask"],
            )
            loss = masked_mse_loss(pred, inp["target_velocity"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
            return loss, {}, None

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_groot_policy(pt_policy),
        )

    # ── Wave 1: VLAs (pi0_fast, dm05, evo1, molmoact2, eo1) ──────────────────────
    if ptype == "pi0_fast":
        from tt_lerobot.models.joint_vla_ttml import masked_cross_entropy_loss
        from tt_lerobot.models.pi0_fast_ttml import PI0FastTTML, PI0FastTTMLConfig, extract_pi0_fast_inputs

        tt_model = PI0FastTTML(PI0FastTTMLConfig.from_pi0_fast_policy(pt_policy))
        tt_model.load_from_pi0_fast_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _step(proc_batch, sw, is_train):
            inp = extract_pi0_fast_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            logits = run_model(
                inp["prefix_embs"], inp["attn_mask"], inp["cos"], inp["sin"],
                logit_start=inp["logit_start"], logit_end=inp["logit_end"],
            )
            loss = masked_cross_entropy_loss(
                logits, inp["targets_u32"], inp["text_loss_mask"], valid_token_count=inp["valid_token_count"]
            )
            return loss, {}, None

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_pi0_fast_policy(pt_policy),
        )

    if ptype == "dm05":
        from tt_lerobot.models.dm05_ttml import DM05ActionExpertTTML, DM05TTMLConfig, extract_dm05_inputs

        tt_model = DM05ActionExpertTTML(DM05TTMLConfig.from_dm05_policy(pt_policy))
        tt_model.load_from_dm05_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _step(proc_batch, sw, is_train):
            inp = extract_dm05_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            pred = run_model(
                inp["noisy_actions"], inp["time_emb_sin"], inp["prefix_kv"],
                inp["attn_masks"], inp["cos_per_layer"], inp["sin_per_layer"],
            )
            loss = masked_mse_loss(pred, inp["target_velocity"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
            return loss, {}, None

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_dm05_policy(pt_policy),
        )

    if ptype == "evo1":
        from tt_lerobot.models.evo1_ttml import Evo1FlowHeadTTML, Evo1TTMLConfig, extract_evo1_inputs

        emb_id = int(os.environ.get("TT_EVO1_EMBODIMENT_ID", "0"))
        tt_model = Evo1FlowHeadTTML(Evo1TTMLConfig.from_evo1_policy(pt_policy, embodiment_id=emb_id))
        tt_model.load_from_evo1_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _step(proc_batch, sw, is_train):
            inp = extract_evo1_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            pred = run_model(
                inp["noisy_actions"], inp["fused_tokens"], inp["time_emb"], inp["cross_mask"],
                state=inp["state"], act_pos_enc=inp["act_pos_enc"],
            )
            loss = masked_mse_loss(pred, inp["target_velocity"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
            return loss, {}, None

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_evo1_policy(pt_policy),
        )

    if ptype == "molmoact2":
        from tt_lerobot.models.molmoact2_ttml import (
            MolmoAct2ActionExpertTTML,
            MolmoAct2TTMLConfig,
            extract_molmoact2_inputs,
        )

        tt_model = MolmoAct2ActionExpertTTML(MolmoAct2TTMLConfig.from_molmoact2_policy(pt_policy))
        tt_model.load_from_molmoact2_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _step(proc_batch, sw, is_train):
            inp = extract_molmoact2_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            pred = run_model(
                inp["noisy_actions"], inp["time_sin"], inp["encoder_kv_raw"],
                inp["self_mask"], inp["cross_mask"], inp["cos"], inp["sin"],
            )
            loss = masked_mse_loss(pred, inp["target_velocity"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
            return loss, {}, None

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_molmoact2_policy(pt_policy),
        )

    if ptype == "eo1":
        from tt_lerobot.models.eo1_ttml import EO1BackboneTTML, EO1TTMLConfig, extract_eo1_inputs

        tt_model = EO1BackboneTTML(EO1TTMLConfig.from_eo1_policy(pt_policy))
        tt_model.load_from_eo1_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _step(proc_batch, sw, is_train):
            inp = extract_eo1_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            v_pred, _ = run_model(
                inp["prefix_embs"], inp["noisy_actions"], inp["time_emb_expanded"],
                inp["attn_mask"], inp["cos"], inp["sin"],
            )
            loss = masked_mse_loss(v_pred, inp["target_velocity"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
            return loss, {}, None

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_eo1_policy(pt_policy),
        )

    # ── Wave 2: Specialized VLAs (nat_vla, wall_oss_05, lingbot_vla_v2) ──────────
    if ptype == "nat_vla":
        from tt_lerobot.models.joint_vla_ttml import masked_cross_entropy_loss
        from tt_lerobot.models.nat_vla_ttml import NATVLATTML, NATVLATTMLConfig, extract_nat_vla_inputs

        tt_model = NATVLATTML(NATVLATTMLConfig.from_nat_vla_policy(pt_policy))
        tt_model.load_from_nat_vla_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _step(proc_batch, sw, is_train):
            inp = extract_nat_vla_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            logits = run_model(
                inp["inputs_embeds"], inp["attn_mask"], inp["cos"], inp["sin"],
                pad_mask_4d=inp["pad_mask_4d"],
                logit_start=inp["logit_start"], logit_end=inp["logit_end"],
            )
            loss = masked_cross_entropy_loss(
                logits, inp["target_ids"], inp["loss_mask"], valid_token_count=inp["valid_token_count"]
            )
            return loss, {}, None

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_nat_vla_policy(pt_policy),
        )

    if ptype == "wall_oss_05":
        from tt_lerobot.models.wall_oss_05_ttml import (
            WallOSS05MoTTTML,
            WallOSS05TTMLConfig,
            extract_wall_oss_inputs,
        )

        tt_model = WallOSS05MoTTTML(WallOSS05TTMLConfig.from_wall_oss_policy(pt_policy))
        tt_model.load_from_wall_oss_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _step(proc_batch, sw, is_train):
            inp = extract_wall_oss_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            _, h_act = run_model(inp["h_vlm"], inp["h_act"], inp["attn_mask"], inp["cos"], inp["sin"])
            pred = tt_model.action_proj_back(h_act) if tt_model.action_proj_back is not None else h_act
            loss = masked_mse_loss(pred, inp["target_velocity"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
            return loss, {}, None

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_wall_oss_policy(pt_policy),
        )

    if ptype == "lingbot_vla_v2":
        from tt_lerobot.models.lingbot_vla_v2_ttml import (
            LingBotVLAV2ExpertTTML,
            LingBotVLAV2TTMLConfig,
            extract_lingbot_vla_v2_inputs,
        )

        tt_model = LingBotVLAV2ExpertTTML(LingBotVLAV2TTMLConfig.from_lingbot_vla_v2_policy(pt_policy))
        tt_model.load_from_lingbot_vla_v2_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _step(proc_batch, sw, is_train):
            inp = extract_lingbot_vla_v2_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            h_out = run_model(
                inp["suffix_embeds"], inp["prefix_kv"], inp["attn_masks"], inp["cos"], inp["sin"]
            )
            pred = tt_model.action_out_proj(h_out) if tt_model.action_out_proj is not None else h_out
            loss = masked_mse_loss(pred, inp["target_velocity"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
            return loss, {}, None

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_lingbot_vla_v2_policy(pt_policy),
        )

    # ── Wave 3: WAMs (lawam, cosmos3_nano, cosmos3_edge, fastwam, longwam, lingbot_va) ─
    if ptype == "lawam":
        from tt_lerobot.models.lawam_ttml import LaWAMFlowHeadTTML, LaWAMTTMLConfig, extract_lawam_inputs

        emb_id = int(os.environ.get("TT_LAWAM_EMBODIMENT_ID", "0"))
        tt_model = LaWAMFlowHeadTTML(LaWAMTTMLConfig.from_lawam_policy(pt_policy, embodiment_id=emb_id))
        tt_model.load_from_lawam_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _step(proc_batch, sw, is_train):
            inp = extract_lawam_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            pred = run_model(
                inp["h_vision"], inp["h_vlm"], inp["noisy_actions"], inp["dit_time_proj"],
                inp["cross_mask_img"], inp["cross_mask_txt"], inp["self_mask"],
                state=inp["state"], hidden_pos_emb=inp["hidden_pos_emb"],
            )
            loss = masked_mse_loss(pred, inp["target_velocity"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
            return loss, {}, None

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_lawam_policy(pt_policy),
        )

    if ptype in ("cosmos3_nano", "cosmos3_edge"):
        from tt_lerobot.models.cosmos3_ttml import Cosmos3MoTTTML, Cosmos3TTMLConfig, extract_cosmos3_inputs

        tt_model = Cosmos3MoTTTML(Cosmos3TTMLConfig.from_cosmos3_policy(pt_policy))
        tt_model.load_from_cosmos3_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _scalar(t):
            if loss_composer is not None:
                return float(np.mean(t.to_numpy(ttnn.DataType.FLOAT32, composer=loss_composer).reshape(-1)))
            return float(t.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])

        def _step(proc_batch, sw, is_train):
            inp = extract_cosmos3_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            v_vel, a_vel = run_model(
                inp["inputs_embeds_u"], inp["video_patches"], inp["video_time_sin"],
                inp["noisy_actions"], inp["action_time_sin"],
                inp["cos_u"], inp["sin_u"], inp["cos_g"], inp["sin_g"],
                inp["mask_u"], inp["mask_g"],
                video_time_mask=inp["video_time_mask"], action_time_mask=inp["action_time_mask"],
            )
            v_loss = masked_mse_loss(v_vel, inp["video_target"], inp["video_loss_mask"], valid_count=inp["video_valid_count"])
            a_loss = masked_mse_loss(a_vel, inp["action_target"], inp["action_loss_mask"], valid_count=inp["action_valid_count"])
            total = ttml.ops.binary.add(
                ttml.ops.binary.mul(v_loss, float(inp["video_loss_weight"])),
                ttml.ops.binary.mul(a_loss, float(inp["action_loss_weight"])),
            )
            return total, {"video_loss": _scalar(v_loss), "action_loss": _scalar(a_loss)}, None

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_cosmos3_policy(pt_policy),
        )

    if ptype == "fastwam":
        from tt_lerobot.models.fastwam_ttml import FastWAMDiTTTML, FastWAMTTMLConfig, extract_fastwam_inputs

        tt_model = FastWAMDiTTTML(FastWAMTTMLConfig.from_fastwam_policy(pt_policy))
        tt_model.load_from_fastwam_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _step(proc_batch, sw, is_train):
            inp = extract_fastwam_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            pred_a, _ = run_model(
                inp["noisy_actions"], inp["act_time_sin"], inp["act_cos"], inp["act_sin"],
                inp["self_attn_mask"], context=inp["context"], act_context_mask=inp["act_context_mask"],
            )
            loss = masked_mse_loss(pred_a, inp["target"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
            return loss, {}, None

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_fastwam_policy(pt_policy),
        )

    if ptype == "longwam":
        from tt_lerobot.models.longwam_ttml import LongWAMDiTTTML, LongWAMTTMLConfig, extract_longwam_inputs

        tt_model = LongWAMDiTTTML(LongWAMTTMLConfig.from_longwam_policy(pt_policy))
        tt_model.load_from_longwam_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _scalar(t):
            if loss_composer is not None:
                return float(np.mean(t.to_numpy(ttnn.DataType.FLOAT32, composer=loss_composer).reshape(-1)))
            return float(t.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])

        def _step(proc_batch, sw, is_train):
            inp = extract_longwam_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            v_pred, a_pred = run_model(
                inp["video_tokens"], inp["noisy_actions"], inp["vid_time_sin"], inp["act_time_sin"],
                inp["context"], inp["vid_cos"], inp["vid_sin"], inp["act_cos"], inp["act_sin"],
                inp["mixed_mask"], inp["vid_ctx_mask"], inp["act_ctx_mask"],
            )
            v_loss = masked_mse_loss(v_pred, inp["video_target"], inp["video_loss_mask"], valid_count=inp["video_valid_count"])
            a_loss = masked_mse_loss(a_pred, inp["action_target"], inp["action_loss_mask"], valid_count=inp["action_valid_count"])
            total = ttml.ops.binary.add(v_loss, a_loss)
            return total, {"video_loss": _scalar(v_loss), "action_loss": _scalar(a_loss)}, None

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_longwam_policy(pt_policy),
        )

    if ptype == "lingbot_va":
        from tt_lerobot.models.lingbot_va_ttml import LingBotVADiTTTML, LingBotVATTMLConfig, extract_lingbot_va_inputs

        tt_model = LingBotVADiTTTML(LingBotVATTMLConfig.from_lingbot_va_policy(pt_policy))
        tt_model.load_from_lingbot_va_policy(pt_policy)
        run_model = _finalize_model(tt_model)

        def _step(proc_batch, sw, is_train):
            inp = extract_lingbot_va_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper, sample_weights=sw)
            _, a_pred = run_model(
                inp["text_emb"], inp["cos"], inp["sin"], inp["self_mask"], inp["cross_mask"],
                latent_patches=inp["latent_patches"], latent_time_sin=inp["latent_time_sin"],
                action_tokens=inp["action_tokens"], action_time_sin=inp["action_time_sin"],
            )
            loss = masked_mse_loss(a_pred, inp["action_target"], inp["action_loss_mask"], valid_count=inp["action_valid_count"])
            return loss, {}, None

        return _PolicyTrainingAdapter(
            pt_policy, tt_model, run_model,
            forward_and_loss=_step,
            export_fn=lambda: tt_model.export_to_lingbot_va_policy(pt_policy),
        )

    raise ValueError(
        f"Unsupported policy.type={ptype!r} for Blackhole tt-lerobot-train. "
        f"Supported: {', '.join(SUPPORTED_TT_POLICIES)}"
    )


def train_unified(cfg: TrainPipelineConfig) -> Dict[str, Any]:
    """Run upstream-compatible ``TrainPipelineConfig`` end-to-end on Tenstorrent Blackhole."""
    import lerobot.policies  # noqa: F401 - registers all policy configs for --policy.path
    import lerobot.rewards  # noqa: F401 - registers all reward configs for --reward_model.path
    import ttml
    import ttnn

    if cfg.policy is None and getattr(cfg, "reward_model", None) is None:
        cfg._resolve_pretrained_from_cli()
    if cfg.policy is None and getattr(cfg, "reward_model", None) is not None:
        return _train_reward_model(cfg)
    if cfg.policy is None:
        raise ValueError("TrainPipelineConfig requires --policy.type=<...>, --policy.path=<...>, or --reward_model.*")
    if cfg.use_policy_training_preset and not cfg.resume:
        if cfg.optimizer is None:
            cfg.optimizer = cfg.policy.get_optimizer_preset()
        if cfg.scheduler is None:
            cfg.scheduler = cfg.policy.get_scheduler_preset()
    ptype = cfg.policy.type
    if ptype not in SUPPORTED_TT_POLICIES:
        raise ValueError(f"Unsupported policy type {ptype!r}; supported: {SUPPORTED_TT_POLICIES}")

    chips, use_fsdp = _resolve_topology(cfg)
    grad_accum = max(1, int(getattr(cfg.accelerator.gradient_accumulation, "steps", 1)))
    if cfg.batch_size % chips != 0:
        raise ValueError(f"batch_size ({cfg.batch_size}) must be divisible by chips ({chips})")

    seed = int(cfg.seed if cfg.seed is not None else 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    ds_meta = LeRobotDatasetMetadata(cfg.dataset.repo_id, root=cfg.dataset.root)
    rename_map = dict(cfg.rename_map or {})
    ds_feats = dataset_to_policy_features(ds_meta.features)
    renamed_feats = {rename_map.get(k, k): v for k, v in ds_feats.items()}

    policy_cfg = cfg.policy
    policy_cfg.device = "cpu"
    # LoRA is injected natively on Blackhole via ttml.modules.LoraModel; keep host PyTorch base clean for weight transfer
    if hasattr(policy_cfg, "use_peft"):
        policy_cfg.use_peft = False
    if not policy_cfg.output_features:
        policy_cfg.output_features = {k: v for k, v in renamed_feats.items() if v.type is FeatureType.ACTION}
    if not policy_cfg.input_features:
        policy_cfg.input_features = {k: v for k, v in renamed_feats.items() if k not in policy_cfg.output_features}

    delta_timestamps = _compute_delta_timestamps(policy_cfg, ds_meta, rename_map)
    train_eps, eval_eps = split_train_eval_episodes(
        ds_meta.total_episodes,
        episodes=cfg.dataset.episodes,
        exclude_episodes=cfg.dataset.exclude_episodes,
        eval_split=float(cfg.dataset.eval_split or 0.0),
        seed=seed,
    )

    train_dataset = build_lerobot_dataset(
        cfg.dataset.repo_id,
        root=cfg.dataset.root,
        episodes=train_eps,
        delta_timestamps=delta_timestamps,
        image_transforms=cfg.dataset.image_transforms,
        streaming=bool(cfg.dataset.streaming),
        seed=seed,
        total_episodes=ds_meta.total_episodes,
    )
    eval_dataset = (
        build_lerobot_dataset(
            cfg.dataset.repo_id,
            root=cfg.dataset.root,
            episodes=eval_eps,
            delta_timestamps=delta_timestamps,
            image_transforms=None,
            streaming=False,
            seed=seed,
        )
        if eval_eps
        else None
    )

    pt_policy = make_policy(cfg=policy_cfg, ds_meta=ds_meta, rename_map=rename_map)
    pt_policy.float()

    renamed_stats = _ensure_quantile_stats_if_needed(
        rename_stats(ds_meta.stats, rename_map), train_dataset, rename_map, policy_cfg
    )
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=pt_policy.config,
        pretrained_path=getattr(policy_cfg, "pretrained_path", None),
        dataset_stats=renamed_stats,
        preprocessor_overrides={
            "device_processor": {"device": "cpu"},
            "rename_observations_processor": {"rename_map": rename_map},
        },
    )

    rabc_weighter = None
    sw_cfg = cfg.sample_weighting
    if sw_cfg is not None and sw_cfg.score_name:
        rabc_weighter = build_rabc_weighter(
            train_dataset,
            sw_cfg.score_name,
            signal_name=sw_cfg.signal_name,
            chunk_size=int(getattr(policy_cfg, "chunk_size", getattr(policy_cfg, "horizon", 50))),
            kappa=float(sw_cfg.kappa),
        )

    out_root = Path(cfg.output_dir or f"outputs/tt_{ptype}")
    out_root.mkdir(parents=True, exist_ok=True)
    try:
        cfg.save_pretrained(out_root)
    except Exception:
        pass

    trackio_proj = cfg.trackio.project if (cfg.trackio is not None and cfg.trackio.enable) else None
    metrics_logger = MetricsLogger(
        jsonl_path=out_root / "metrics.jsonl",
        trackio_project=trackio_proj,
        run_name=cfg.job_name or out_root.name,
    )

    lr, min_lr, warmup_steps, weight_decay, grad_clip = _resolve_lr_and_optim(cfg, policy_cfg)
    ema = TTParameterEMA(cfg.ema) if cfg.ema is not None else None
    eff_bs = cfg.batch_size * grad_accum
    print(
        f"[tt-lerobot-train] policy={ptype} dataset={cfg.dataset.repo_id} "
        f"chips={chips} fsdp={use_fsdp} bs={cfg.batch_size}x{grad_accum}={eff_bs} "
        f"steps={cfg.steps} lr={lr:.2e} ema={cfg.ema.type if cfg.ema else None} "
        f"eval_eps={len(eval_eps) if eval_eps else 0} img_tf={getattr(cfg.dataset.image_transforms, 'enable', False)}"
    )

    data_axis = "fsdp" if use_fsdp else "dp"
    ttml.open_device_mesh(ttml.Mesh((1, chips), ("tp", data_axis)))
    adapter: Optional[_PolicyTrainingAdapter] = None
    try:
        mesh = ttml.mesh()
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        dp_mapper = mesh.axis_mapper(data_axis, tdim=0) if chips > 1 else None
        loss_composer = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0) if chips > 1 else None
        grad_composer = ttnn.ConcatMeshToTensor(dev, dim=0) if chips > 1 else None

        adapter = _build_adapter(
            cfg, pt_policy,
            chips=chips, use_fsdp=use_fsdp, dp_mapper=dp_mapper,
            loss_composer=loss_composer, grad_composer=grad_composer, dev=dev, lr=lr, weight_decay=weight_decay,
        )
        trainable = adapter.tt_model.trainable_parameters()
        opt, init_lrs, grad_clip, opt_type = build_tt_optimizer(cfg.optimizer, trainable, policy_cfg)
        lr_scheduler = TTUpstreamLRScheduler(
            cfg.scheduler,
            init_lrs,
            cfg.steps,
            fallback_min_lr_ratio=min_lr / max(lr, 1e-12),
            fallback_warmup_steps=warmup_steps,
        )
        host_base_lrs = (
            [float(pg["lr"]) for pg in adapter.host_opt.param_groups]
            if adapter.host_opt is not None
            else None
        )

        start_step = 0
        if cfg.resume:
            resume_dir = cfg.checkpoint_path or out_root
            start_step = load_training_state(
                resume_dir,
                trainable_params=trainable,
                optimizer=opt,
                rng=rng,
                ema=ema,
                lr_scheduler=lr_scheduler,
            )

        train_iter = make_infinite_dataloader(
            train_dataset, cfg.batch_size, streaming=bool(cfg.dataset.streaming), num_workers=0
        )
        eval_loader = (
            torch.utils.data.DataLoader(eval_dataset, batch_size=cfg.batch_size, shuffle=False, drop_last=True, num_workers=0)
            if eval_dataset is not None and len(eval_dataset) >= cfg.batch_size
            else None
        )

        def _export(target_dir: Path, use_ema: bool = True) -> None:
            backup = None
            if use_ema and ema is not None and len(ema.state_dict()) > 0:
                backup = ema.swap_in(trainable, host_params=adapter.host_params, chips=chips, composer=loss_composer)
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                adapter.export_fn()
                pt_policy.save_pretrained(target_dir)
                preprocessor.save_pretrained(target_dir)
                postprocessor.save_pretrained(target_dir)
                try:
                    cfg.save_pretrained(target_dir)
                except Exception:
                    pass
            finally:
                if backup is not None:
                    ema.restore(backup, trainable, host_params=adapter.host_params)

        def _run_val_loss() -> Optional[float]:
            if eval_loader is None:
                return None
            max_batches = max(1, int(cfg.eval_steps or 10))
            backup = None
            if ema is not None and len(ema.state_dict()) > 0:
                backup = ema.swap_in(trainable, host_params=adapter.host_params, chips=chips, composer=loss_composer)
            vals: List[float] = []
            try:
                adapter.run_model.eval()
                with ttml.common.utils.no_grad():
                    for b_i, raw_b in enumerate(eval_loader):
                        if b_i >= max_batches:
                            break
                        proc_b = preprocessor(raw_b)
                        loss_t, _, _ = adapter.forward_and_loss(proc_b, None, False)
                        if loss_composer is not None:
                            vals.append(float(np.mean(loss_t.to_numpy(ttnn.DataType.FLOAT32, composer=loss_composer).reshape(-1))))
                        else:
                            vals.append(float(loss_t.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0]))
                        ttml.autograd.AutoContext.get_instance().reset_graph()
            finally:
                adapter.run_model.train()
                if backup is not None:
                    ema.restore(backup, trainable, host_params=adapter.host_params)
            return float(np.mean(vals)) if vals else None

        loss_history: List[float] = []
        val_history: List[Tuple[int, float]] = []
        sim_eval_history: List[Dict[str, Any]] = []
        best_sim_score = -1e9
        best_val_loss = float("inf")
        t0 = time.perf_counter()

        for step in range(start_step, cfg.steps):
            group_lrs = lr_scheduler.apply_to(opt, adapter.host_opt, host_base_lrs)
            cur_lr = float(group_lrs[0])
            opt.zero_grad()
            if adapter.host_opt is not None:
                adapter.host_opt.zero_grad()

            step_loss_sum = 0.0
            extra_metrics: Dict[str, float] = {}
            t_step0 = time.perf_counter()

            for _m in range(grad_accum):
                raw_b = next(train_iter)
                sw_np = None
                if rabc_weighter is not None:
                    w_t, _ = rabc_weighter.compute_batch_weights(raw_b)
                    sw_np = w_t.cpu().numpy()
                proc_b = preprocessor(raw_b)
                loss_t, m_dict, bwd_hook = adapter.forward_and_loss(proc_b, sw_np, True)
                extra_metrics.update(m_dict)
                loss_bwd = loss_t if grad_accum == 1 else ttml.ops.binary.mul(loss_t, 1.0 / float(grad_accum))
                loss_bwd.backward(False)
                if bwd_hook is not None:
                    bwd_hook()
                ttml.autograd.AutoContext.get_instance().reset_graph()
                if loss_composer is not None:
                    step_loss_sum += float(np.mean(loss_t.to_numpy(ttnn.DataType.FLOAT32, composer=loss_composer).reshape(-1)))
                else:
                    step_loss_sum += float(loss_t.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])

            if chips > 1:
                ttml.sync_gradients(trainable)
            if grad_clip > 0:
                ttml.core.clip_grad_norm(trainable, grad_clip)
            opt.step()
            if adapter.host_opt is not None:
                if grad_clip > 0 and adapter.host_params:
                    torch.nn.utils.clip_grad_norm_(list(adapter.host_params.values()), grad_clip)
                adapter.host_opt.step()
            if adapter.post_step_fn is not None:
                adapter.post_step_fn()
            lr_scheduler.step()
            if ema is not None:
                ema.update(step + 1, trainable, host_params=adapter.host_params, chips=chips, composer=loss_composer)

            wall_dt = time.perf_counter() - t_step0
            loss_val = step_loss_sum / float(grad_accum)
            loss_history.append(loss_val)

            rec = {"loss": loss_val, "lr": cur_lr, "wall_ms": wall_dt * 1000.0, "samples_per_sec": eff_bs / max(wall_dt, 1e-9), **extra_metrics}

            # Periodic validation loss
            eval_freq = int(cfg.save_freq) if cfg.save_freq > 0 else max(1, int(cfg.log_freq))
            if eval_loader is not None and ((step + 1) % eval_freq == 0 or step == cfg.steps - 1):
                vl = _run_val_loss()
                if vl is not None:
                    rec["val_loss"] = vl
                    val_history.append((step + 1, vl))
                    if vl < best_val_loss:
                        best_val_loss = vl

            metrics_logger.log(step + 1, rec)
            if step == start_step or (cfg.log_freq > 0 and (step + 1) % cfg.log_freq == 0) or step == cfg.steps - 1:
                vl_s = f" val={rec['val_loss']:.4f}" if "val_loss" in rec else ""
                print(f"[step {step+1:5d}/{cfg.steps}] loss={loss_val:.4f}{vl_s} lr={cur_lr:.2e} wall={wall_dt*1000:.1f}ms")

            # Periodic checkpoint
            if cfg.save_checkpoint and cfg.save_freq > 0 and (step + 1) % cfg.save_freq == 0 and (step + 1) < cfg.steps:
                ckpt_step_dir = out_root / "checkpoints" / f"{step + 1:06d}"
                save_training_state(
                    ckpt_step_dir, step=step + 1, trainable_params=trainable, optimizer=opt,
                    chips=chips, rng=rng, ema=ema, lr_scheduler=lr_scheduler,
                )
                _export(ckpt_step_dir / "pretrained_model")

            # Periodic in-training closed-loop sim eval + best_model tracking
            if cfg.env is not None and cfg.env_eval_freq > 0 and ((step + 1) % cfg.env_eval_freq == 0 or step == cfg.steps - 1):
                eval_ckpt_dir = out_root / "_inline_eval_ckpt"
                _export(eval_ckpt_dir)
                eval_info = run_inline_sim_eval(
                    eval_ckpt_dir, cfg.env, cfg.eval,
                    chips=chips, seed=seed,
                    output_dir=out_root / f"eval_step_{step + 1:06d}",
                    rename_map=rename_map or None,
                )
                overall = eval_info.get("overall", {})
                sim_score = float(overall.get("pc_success", 0.0)) + float(overall.get("avg_max_reward", 0.0))
                sim_eval_history.append({"step": step + 1, "overall": overall})
                metrics_logger.log(step + 1, {f"eval/{k}": v for k, v in overall.items() if isinstance(v, (int, float))})
                print(f"[inline-eval step {step+1}] overall={overall}")
                if sim_score > best_sim_score:
                    best_sim_score = sim_score
                    best_dir = out_root / "best_model"
                    if best_dir.exists():
                        shutil.rmtree(best_dir)
                    shutil.copytree(eval_ckpt_dir, best_dir)
                shutil.rmtree(eval_ckpt_dir, ignore_errors=True)

        export_dir = out_root / "pretrained_model"
        if cfg.save_checkpoint:
            _export(export_dir)
            save_training_state(
                out_root, step=cfg.steps, trainable_params=trainable, optimizer=opt,
                chips=chips, rng=rng, ema=ema, lr_scheduler=lr_scheduler,
            )
            if cfg.save_checkpoint_to_hub or (getattr(policy_cfg, "push_to_hub", False) and getattr(policy_cfg, "repo_id", None)):
                hub_repo = getattr(policy_cfg, "repo_id", None)
                if hub_repo:
                    push_checkpoint_to_hub(export_dir, hub_repo, private=getattr(policy_cfg, "private", None))

        summary = {
            "policy_type": ptype,
            "optimizer_type": opt_type,
            "scheduler_type": lr_scheduler.name,
            "dataset_repo_id": cfg.dataset.repo_id,
            "chips": chips,
            "fsdp": use_fsdp,
            "completed_steps": cfg.steps,
            "initial_loss": loss_history[0] if loss_history else None,
            "final_loss": loss_history[-1] if loss_history else None,
            "val_history": val_history,
            "sim_eval_history": sim_eval_history,
            "ema_updates": ema.num_updates if ema is not None else 0,
            "total_wall_s": time.perf_counter() - t0,
        }
        (out_root / "train_summary.json").write_text(json.dumps(summary, indent=2, default=str))
        return summary
    finally:
        metrics_logger.close()
        if adapter is not None and adapter.cleanup_fn is not None:
            adapter.cleanup_fn()
        ttml.close_device_mesh()


@parser.wrap()
def _train_cli(cfg: TrainPipelineConfig) -> None:
    train_unified(cfg)


def _train_reward_model(cfg: TrainPipelineConfig) -> Dict[str, Any]:
    """Train upstream ``RewardModelConfig`` (``sarm`` or ``reward_classifier``) on Tenstorrent Blackhole."""
    import ttml
    import ttnn
    from lerobot.rewards import make_reward_model, make_reward_pre_post_processors

    rm_cfg = cfg.reward_model
    assert rm_cfg is not None
    rtype = str(rm_cfg.type)
    if rtype not in ("sarm", "reward_classifier"):
        raise ValueError(
            f"Reward model {rtype!r} is not trainable on Blackhole "
            "(upstream trainable reward models: 'sarm', 'reward_classifier'; "
            "'robometer' and 'topreward' are inference-only via tt-lerobot-score)."
        )

    if cfg.use_policy_training_preset and not cfg.resume:
        if cfg.optimizer is None:
            cfg.optimizer = rm_cfg.get_optimizer_preset()
        if cfg.scheduler is None:
            cfg.scheduler = rm_cfg.get_scheduler_preset()

    chips, use_fsdp = _resolve_topology(cfg)
    grad_accum = max(1, int(getattr(cfg.accelerator.gradient_accumulation, "steps", 1)))
    if cfg.batch_size % chips != 0:
        raise ValueError(f"batch_size ({cfg.batch_size}) must be divisible by chips ({chips})")

    seed = int(cfg.seed if cfg.seed is not None else 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    ds_meta = LeRobotDatasetMetadata(cfg.dataset.repo_id, root=cfg.dataset.root)
    rename_map = dict(cfg.rename_map or {})
    ds_feats = dataset_to_policy_features(ds_meta.features)
    renamed_feats = {rename_map.get(k, k): v for k, v in ds_feats.items()}

    rm_cfg.device = "cpu"
    if not rm_cfg.input_features:
        rm_cfg.input_features = {k: v for k, v in renamed_feats.items() if v.type is not FeatureType.ACTION}
    if not rm_cfg.output_features:
        rm_cfg.output_features = {}

    train_eps, _ = split_train_eval_episodes(
        ds_meta.total_episodes,
        episodes=cfg.dataset.episodes,
        exclude_episodes=cfg.dataset.exclude_episodes,
        eval_split=0.0,
        seed=seed,
    )
    train_dataset = build_lerobot_dataset(
        cfg.dataset.repo_id,
        root=cfg.dataset.root,
        episodes=train_eps,
        streaming=bool(cfg.dataset.streaming),
        seed=seed,
        total_episodes=ds_meta.total_episodes,
    )

    pt_rm = make_reward_model(rm_cfg, dataset_stats=rename_stats(ds_meta.stats, rename_map), dataset_meta=ds_meta)
    pt_rm.float()
    preprocessor, postprocessor = make_reward_pre_post_processors(
        rm_cfg, dataset_stats=rename_stats(ds_meta.stats, rename_map), dataset_meta=ds_meta
    )

    out_root = Path(cfg.output_dir or f"outputs/tt_reward_{rtype}")
    out_root.mkdir(parents=True, exist_ok=True)
    metrics_logger = MetricsLogger(jsonl_path=out_root / "metrics.jsonl", run_name=cfg.job_name or out_root.name)

    data_axis = "fsdp" if use_fsdp else "dp"
    ttml.open_device_mesh(ttml.Mesh((1, chips), ("tp", data_axis)))
    try:
        mesh = ttml.mesh()
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        dp_mapper = mesh.axis_mapper(data_axis, tdim=0) if chips > 1 else None
        loss_composer = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0) if chips > 1 else None

        if rtype == "sarm":
            from tt_lerobot.rewards.sarm_ttml import SARMTTML, sarm_train_step_ttml

            tt_rm = SARMTTML(pt_rm)
            tt_rm.load_from_sarm_model(pt_rm)
            tt_rm.train()
            step_fn = lambda pb: sarm_train_step_ttml(tt_rm, pt_rm, pb, dp_mapper=dp_mapper)
            export_fn = lambda: tt_rm.export_to_sarm_model(pt_rm)
        else:
            from tt_lerobot.rewards.classifier_ttml import RewardClassifierTTML, classifier_train_step_ttml

            tt_rm = RewardClassifierTTML.from_classifier(pt_rm)
            tt_rm.load_from_classifier(pt_rm)
            tt_rm.train()
            step_fn = lambda pb: classifier_train_step_ttml(tt_rm, pt_rm, pb, dp_mapper=dp_mapper)
            export_fn = lambda: tt_rm.export_to_classifier(pt_rm)

        trainable = tt_rm.trainable_parameters()
        opt, init_lrs, grad_clip, opt_type = build_tt_optimizer(cfg.optimizer, trainable, rm_cfg)
        lr_scheduler = TTUpstreamLRScheduler(cfg.scheduler, init_lrs, cfg.steps)
        ema = TTParameterEMA(cfg.ema) if cfg.ema is not None else None
        start_step = 0
        if cfg.resume:
            start_step = load_training_state(
                cfg.checkpoint_path or out_root,
                trainable_params=trainable,
                optimizer=opt,
                rng=rng,
                ema=ema,
                lr_scheduler=lr_scheduler,
            )

        train_iter = make_infinite_dataloader(
            train_dataset, cfg.batch_size, streaming=bool(cfg.dataset.streaming), num_workers=0
        )
        losses: List[float] = []
        t0 = time.perf_counter()
        for step in range(start_step, cfg.steps):
            cur_lr = float(lr_scheduler.apply_to(opt)[0])
            opt.zero_grad()
            step_loss = 0.0
            for _ in range(grad_accum):
                raw_b = next(train_iter)
                proc_b = preprocessor(raw_b)
                loss_t, _ = step_fn(proc_b)
                loss_bwd = loss_t if grad_accum == 1 else ttml.ops.binary.mul(loss_t, 1.0 / float(grad_accum))
                loss_bwd.backward(False)
                ttml.autograd.AutoContext.get_instance().reset_graph()
                if loss_composer is not None:
                    step_loss += float(np.mean(loss_t.to_numpy(ttnn.DataType.FLOAT32, composer=loss_composer).reshape(-1)))
                else:
                    step_loss += float(loss_t.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])

            if chips > 1:
                ttml.sync_gradients(trainable)
            if grad_clip > 0:
                ttml.core.clip_grad_norm(trainable, grad_clip)
            opt.step()
            lr_scheduler.step()
            if ema is not None:
                ema.update(step + 1, trainable, chips=chips, composer=loss_composer)
            lv = step_loss / float(grad_accum)
            losses.append(lv)
            metrics_logger.log(step + 1, {"loss": lv, "lr": cur_lr})
            if step == start_step or (cfg.log_freq > 0 and (step + 1) % cfg.log_freq == 0) or step == cfg.steps - 1:
                print(f"[reward-{rtype} step {step+1:5d}/{cfg.steps}] loss={lv:.4f} lr={cur_lr:.2e}")

        exp_dir = out_root / "pretrained_model"
        exp_dir.mkdir(parents=True, exist_ok=True)
        export_fn()
        pt_rm.save_pretrained(exp_dir)
        preprocessor.save_pretrained(exp_dir)
        postprocessor.save_pretrained(exp_dir)
        save_training_state(
            out_root, step=cfg.steps, trainable_params=trainable, optimizer=opt,
            chips=chips, rng=rng, ema=ema, lr_scheduler=lr_scheduler,
        )
        summary = {
            "reward_model_type": rtype,
            "optimizer_type": opt_type,
            "scheduler_type": lr_scheduler.name,
            "chips": chips,
            "completed_steps": cfg.steps,
            "initial_loss": losses[0] if losses else None,
            "final_loss": losses[-1] if losses else None,
            "total_wall_s": time.perf_counter() - t0,
        }
        (out_root / "train_summary.json").write_text(json.dumps(summary, indent=2))
        return summary
    finally:
        metrics_logger.close()
        ttml.close_device_mesh()


def main() -> None:
    register_third_party_plugins()
    if _is_legacy_smolvla_cli(sys.argv[1:]):
        from tt_lerobot.train.smolvla_trainer import main as legacy_smolvla_main

        legacy_smolvla_main()
        return
    _train_cli()


if __name__ == "__main__":
    main()
