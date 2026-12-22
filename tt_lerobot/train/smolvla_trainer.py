"""End-to-end SmolVLA fine-tuning on Tenstorrent Blackhole via tt-train (ttml).

Supports:
  - Unmodified upstream ``LeRobotDataset`` v3 (local or Hub, optional episode subset)
  - Unmodified upstream ``SmolVLAPolicy`` pretrained weights (e.g. ``lerobot/smolvla_base``)
    and ``PolicyProcessorPipeline`` (normalization, tokenization, rename_map)
  - 1-chip (``--chips 1``) and 4-chip QuietBox 2 DDP (``--chips 4``, ``bh_1_4_line_ring.textproto``)
  - On-device Blackhole ``ttnn`` SigLIP (1-chip & 4-chip data-parallel) for both ``--cache_vision``
    and online uncached training
  - Action Expert fine-tuning (default) or VLM LoRA + Action Expert (``--lora_rank 8``)
  - RABC sample weighting (``--rabc_score_name`` consuming native ``scores/<name>.parquet``
    from ``tt-lerobot-score`` / ``Robometer-4B`` / ``TOPReward``)
  - Gradient accumulation (``--grad_accum_steps``), periodic checkpoints (``--save_freq``),
    exact resumable training state (``--resume_from`` restoring weights + ``ttml`` AdamW
    moments + step counter + RNG), and JSONL / Trackio / WandB logging
  - Native LeRobot checkpoint export (``save_pretrained`` + preprocessor/postprocessor JSONs)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
import ttml
import ttnn

from lerobot.configs.types import FeatureType
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor import rename_stats
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from lerobot.utils.feature_utils import dataset_to_policy_features

from tt_lerobot.models.siglip_ttnn import SigLIPVisionTTNN
from tt_lerobot.models.smolvla_ttml import (
    SmolVLAFlowMatchingTTML,
    SmolVLATTMLConfig,
    extract_frozen_prefix_inputs,
)
from tt_lerobot.ops.attention import make_attention_mask_tensor
from tt_lerobot.ops.losses import masked_mse_loss
from tt_lerobot.ops.rope import build_hf_rope_cos_sin
from tt_lerobot.train.train_utils import (
    MetricsLogger,
    apply_sample_weights_to_loss_mask,
    build_lerobot_dataset,
    build_rabc_weighter,
    load_training_state,
    make_infinite_dataloader,
    save_training_state,
)


@dataclass
class SmolVLATrainConfig:
    dataset_repo_id: str = "lerobot/svla_so101_pickplace"
    dataset_root: Optional[str] = None
    policy_path: Optional[str] = "lerobot/smolvla_base"
    episodes: Optional[List[int]] = None
    output_dir: str = "outputs/smolvla_ttml"
    steps: int = 100
    batch_size: int = 4  # Global micro-batch size (must be divisible by chips)
    grad_accum_steps: int = 1  # Effective global batch size = batch_size * grad_accum_steps
    lr: float = 1e-4
    min_lr: float = 2.5e-6
    warmup_steps: int = 10
    weight_decay: float = 1e-10
    grad_clip_norm: float = 10.0
    lora_rank: int = 0  # 0 = train_expert_only; >0 = VLM LoRA + Expert
    lora_alpha: float = 16.0
    chips: int = 1  # 1 or 4 (P300_X2 1x4 ring DDP)
    streaming: bool = False  # Zero-download StreamingLeRobotDataset
    cache_vision: bool = False
    cache_file: Optional[str] = None
    max_cached_samples: int = 256
    num_workers: int = 0
    log_interval: int = 10
    seed: int = 42
    rename_map: Optional[Dict[str, str]] = None
    empty_cameras: int = 0
    use_tt_vision: bool = True
    # Production features (Milestone 3)
    rabc_score_name: Optional[str] = None
    rabc_signal: Optional[str] = None
    rabc_kappa: float = 0.01
    save_freq: int = 0
    resume_from: Optional[str] = None
    log_jsonl: Optional[str] = None
    trackio_project: Optional[str] = None
    wandb_project: Optional[str] = None
    save_checkpoint: bool = True
    verify_export: bool = True


def _cosine_lr(step: int, total_steps: int, base_lr: float, min_lr: float, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return base_lr
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def _load_upstream_smolvla(
    train_cfg: SmolVLATrainConfig,
    ds_meta: LeRobotDatasetMetadata,
) -> Tuple[SmolVLAPolicy, Any, Any]:
    """Load unmodified upstream SmolVLAPolicy and its pre/post processors."""
    if train_cfg.policy_path:
        policy_cfg = SmolVLAConfig.from_pretrained(train_cfg.policy_path)
        policy_cfg.device = "cpu"
        policy_cfg.pretrained_path = train_cfg.policy_path
    else:
        policy_cfg = SmolVLAConfig(device="cpu", load_vlm_weights=True)

    policy_cfg.freeze_vision_encoder = True
    policy_cfg.train_expert_only = True
    policy_cfg.train_state_proj = True
    rename_map = train_cfg.rename_map or {}
    # Sync input/output features to the target dataset (after rename_map) so exported
    # config.json matches the target robot's exact state/action dims and camera keys
    # for unmodified lerobot-policy-server & lerobot-rollout admission.
    ds_policy_feats = dataset_to_policy_features(ds_meta.features)
    renamed_ds_feats = {rename_map.get(k, k): v for k, v in ds_policy_feats.items()}
    policy_cfg.output_features = {k: v for k, v in renamed_ds_feats.items() if v.type is FeatureType.ACTION}
    policy_cfg.input_features = {k: v for k, v in renamed_ds_feats.items() if k not in policy_cfg.output_features}
    policy_cfg.empty_cameras = train_cfg.empty_cameras
    policy = make_policy(cfg=policy_cfg, ds_meta=ds_meta, rename_map=rename_map)
    policy.float()
    policy.eval()

    renamed_stats = rename_stats(ds_meta.stats, rename_map)
    preprocessor_overrides = {
        "device_processor": {"device": "cpu"},
        "normalizer_processor": {
            "features": {**policy.config.input_features, **policy.config.output_features},
            "norm_map": policy.config.normalization_mapping,
            "stats": renamed_stats,
        },
        "rename_observations_processor": {"rename_map": rename_map},
    }
    postprocessor_overrides = {
        "unnormalizer_processor": {
            "features": policy.config.output_features,
            "norm_map": policy.config.normalization_mapping,
            "stats": renamed_stats,
        },
    }
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=train_cfg.policy_path,
        dataset_stats=renamed_stats,
        preprocessor_overrides=preprocessor_overrides,
        postprocessor_overrides=postprocessor_overrides,
    )
    return policy, preprocessor, postprocessor


def _precompute_frozen_vision_cache(
    pt_policy: SmolVLAPolicy,
    preprocessor,
    dataset: LeRobotDataset,
    max_samples: int,
    seed: int,
    *,
    tt_vision: Optional[SigLIPVisionTTNN] = None,
) -> List[Dict[str, np.ndarray]]:
    """Precompute frozen SigLIP image + language prefix embeddings once into host RAM."""
    from lerobot.policies.common.vla_utils import make_att_2d_masks

    m = pt_policy.model
    vwe = m.vlm_with_expert
    cfg = pt_policy.config
    rng = np.random.default_rng(seed)

    total = len(dataset)
    n = min(total, max_samples) if max_samples > 0 else total
    indices = rng.choice(total, size=n, replace=False) if n < total else np.arange(total)

    backend_lbl = "Blackhole ttnn SigLIP" if tt_vision is not None else "CPU SigLIP"
    print(f"[cache_vision] Precomputing frozen {backend_lbl} + language prefix for {n} samples (of {total})...")
    t0 = time.perf_counter()
    cached: List[Dict[str, np.ndarray]] = []
    chunk_sz = 8
    with torch.no_grad():
        for start in range(0, len(indices), chunk_sz):
            batch_idx = indices[start : start + chunk_sz]
            items = [dataset[int(i)] for i in batch_idx]
            raw_batch = torch.utils.data.default_collate(items)
            global_idx = raw_batch.get("index")
            batch = preprocessor(raw_batch)

            images, img_masks = pt_policy.prepare_images(batch)
            state = pt_policy.prepare_state(batch).float()
            lang_tokens = batch[OBS_LANGUAGE_TOKENS]
            lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
            actions = pt_policy.prepare_action(batch).float()
            actions_is_pad = batch.get("action_is_pad")
            bsize = actions.shape[0]

            if tt_vision is not None and len(images) > 0:
                stacked_imgs = torch.cat(list(images), dim=0)
                img_embs_list = list(tt_vision(stacked_imgs).split([int(im.shape[0]) for im in images], dim=0))
            else:
                img_embs_list = [vwe.embed_image(img).float() for img in images]

            embs = []
            pad_masks = []
            att_masks: List[int] = []
            for img_emb, img_mask in zip(img_embs_list, img_masks, strict=False):
                img_emb = img_emb * math.sqrt(img_emb.shape[-1])
                num_img = img_emb.shape[1]
                embs.append(img_emb)
                pad_masks.append(img_mask[:, None].expand(bsize, num_img))
                att_masks += [0] * num_img

            lang_emb = vwe.embed_language_tokens(lang_tokens).float()
            lang_emb = lang_emb * math.sqrt(lang_emb.shape[-1])
            embs.append(lang_emb)
            pad_masks.append(lang_masks.bool())
            att_masks += [0] * lang_emb.shape[1]

            frozen_prefix = torch.cat(embs, dim=1).cpu().numpy().astype(np.float16)

            state_mask = torch.ones((bsize, 1), dtype=torch.bool)
            pad_masks.append(state_mask)
            att_masks += [1]
            prefix_pad = torch.cat(pad_masks, dim=1)
            prefix_att = torch.tensor(att_masks, dtype=torch.bool)[None, :].expand(bsize, -1)

            suffix_pad = torch.ones((bsize, cfg.chunk_size), dtype=torch.bool)
            suffix_att = torch.ones((bsize, cfg.chunk_size), dtype=torch.bool)
            full_pad = torch.cat([prefix_pad, suffix_pad], dim=1)
            full_att = torch.cat([prefix_att, suffix_att], dim=1)
            att_2d = make_att_2d_masks(full_pad, full_att).cpu().numpy()
            pos_ids = (torch.cumsum(full_pad, dim=1) - 1).clamp_min(0).cpu().numpy()

            action_dim = cfg.action_feature.shape[0] if cfg.action_feature is not None else cfg.max_action_dim
            loss_mask = np.zeros((bsize, cfg.chunk_size, cfg.max_action_dim), dtype=np.float32)
            loss_mask[:, :, :action_dim] = 1.0
            if actions_is_pad is not None:
                loss_mask *= (~actions_is_pad.bool()).cpu().numpy().astype(np.float32)[:, :, None]

            state_np = state.cpu().numpy().astype(np.float32)
            actions_np = actions.cpu().numpy().astype(np.float32)
            seq_p = prefix_pad.shape[1]

            for j in range(bsize):
                g_idx = int(global_idx[j]) if global_idx is not None else int(batch_idx[j])
                cached.append(
                    {
                        "index": np.int64(g_idx),
                        "frozen_prefix": frozen_prefix[j],
                        "state": state_np[j],
                        "actions": actions_np[j],
                        "loss_mask": loss_mask[j],
                        "att_2d": att_2d[j],
                        "pos_ids": pos_ids[j],
                        "seq_p": np.int32(seq_p),
                    }
                )
    elapsed = time.perf_counter() - t0
    print(f"[cache_vision] Cached {len(cached)} samples in {elapsed:.1f}s ({len(cached)/elapsed:.1f} samples/s)")
    return cached


def _build_step_inputs_from_cache(
    cache: List[Dict[str, np.ndarray]],
    batch_indices: np.ndarray,
    pt_policy: SmolVLAPolicy,
    rng: np.random.Generator,
    dp_mapper=None,
    sample_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    from lerobot.policies.common.flow_matching import FlowConvention, make_flow_matching_inputs
    from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding

    cfg = pt_policy.config
    vwe = pt_policy.model.vlm_with_expert
    bsize = len(batch_indices)
    seq_s = cfg.chunk_size
    seq_p = int(cache[int(batch_indices[0])]["seq_p"])

    frozen_prefix_np = np.stack([cache[int(i)]["frozen_prefix"].astype(np.float32) for i in batch_indices], axis=0)
    state_np = np.stack([cache[int(i)]["state"] for i in batch_indices], axis=0)
    actions_np = np.stack([cache[int(i)]["actions"] for i in batch_indices], axis=0)
    loss_mask_np = np.stack([cache[int(i)]["loss_mask"] for i in batch_indices], axis=0)[:, None, :, :]
    mask_joint_bool = np.stack([cache[int(i)]["att_2d"] for i in batch_indices], axis=0)
    pos_joint = np.stack([cache[int(i)]["pos_ids"] for i in batch_indices], axis=0)

    noise = torch.from_numpy(rng.standard_normal(actions_np.shape).astype(np.float32))
    beta_t = rng.beta(1.5, 1.0, size=(bsize,)).astype(np.float32) * 0.999 + 0.001
    time_t = torch.from_numpy(beta_t)
    x_t, u_t, _ = make_flow_matching_inputs(
        torch.from_numpy(actions_np), noise, time_t, convention=FlowConvention.NOISE_AT_ONE
    )

    time_emb = create_sinusoidal_pos_embedding(
        time_t, vwe.expert_hidden_size, cfg.min_period, cfg.max_period, device=torch.device("cpu")
    ).float()
    time_emb_np = time_emb[:, None, :].expand(bsize, seq_s, vwe.expert_hidden_size).numpy().astype(np.float32)

    pos_prefix = pos_joint[:, :seq_p]
    pos_exp = pos_joint[:, seq_p:]
    pos_exp_local = pos_exp - pos_exp.min(axis=1, keepdims=True)
    mask_prefix_bool = mask_joint_bool[:, :seq_p, :seq_p]
    mask_cross_bool = mask_joint_bool[:, -seq_s:, :seq_p]

    def _upload(arr: np.ndarray) -> ttml.autograd.Tensor:
        t = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(arr, dtype=np.float32),
            ttnn.Layout.TILE,
            ttnn.DataType.BFLOAT16,
            dp_mapper,
        )
        t.set_requires_grad(False)
        return t

    head_dim = int(vwe.config.text_config.head_dim)
    cos_joint, sin_joint = build_hf_rope_cos_sin(pos_joint, head_dim, 10_000.0, mapper=dp_mapper)
    cos_prefix, sin_prefix = build_hf_rope_cos_sin(pos_prefix, head_dim, 10_000.0, mapper=dp_mapper)
    cos_exp_local, sin_exp_local = build_hf_rope_cos_sin(pos_exp_local, head_dim, 10_000.0, mapper=dp_mapper)

    dp_size = ttml.mesh().axis_size("dp") if (dp_mapper is not None and ttml.maybe_mesh() is not None) else 1
    loss_mask_np, valid_count_per_shard = apply_sample_weights_to_loss_mask(loss_mask_np, sample_weights, dp_size)

    return {
        "frozen_prefix_embs": _upload(frozen_prefix_np[:, None, :, :]),
        "state": _upload(state_np[:, None, None, :]),
        "noisy_actions": _upload(x_t.numpy()[:, None, :, :]),
        "target_velocity": _upload(u_t.numpy()[:, None, :, :]),
        "time_emb": _upload(time_emb_np[:, None, :, :]),
        "mask_joint": make_attention_mask_tensor(mask_joint_bool, mapper=dp_mapper),
        "mask_prefix": make_attention_mask_tensor(mask_prefix_bool, mapper=dp_mapper),
        "mask_cross": make_attention_mask_tensor(mask_cross_bool, mapper=dp_mapper),
        "cos_joint": cos_joint,
        "sin_joint": sin_joint,
        "cos_prefix": cos_prefix,
        "sin_prefix": sin_prefix,
        "cos_exp_local": cos_exp_local,
        "sin_exp_local": sin_exp_local,
        "prefix_pad_tail": None,
        "loss_mask": _upload(loss_mask_np),
        "valid_count_per_shard": valid_count_per_shard,
    }


def _export_smolvla_checkpoint(
    export_dir: Path,
    tt_model: SmolVLAFlowMatchingTTML,
    pt_policy: SmolVLAPolicy,
    preprocessor: Any,
    postprocessor: Any,
) -> None:
    export_dir.mkdir(parents=True, exist_ok=True)
    tt_model.export_to_smolvla_policy(pt_policy)
    pt_policy.save_pretrained(export_dir)
    preprocessor.save_pretrained(export_dir)
    postprocessor.save_pretrained(export_dir)


def train_smolvla_ttml(cfg: SmolVLATrainConfig) -> Dict[str, Any]:
    """Run SmolVLA fine-tuning on 1 or 4 Blackhole chips and export native LeRobot checkpoint."""
    if cfg.batch_size % cfg.chips != 0:
        raise ValueError(f"Global batch_size ({cfg.batch_size}) must be divisible by chips ({cfg.chips})")
    if cfg.grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {cfg.grad_accum_steps}")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    ds_meta = LeRobotDatasetMetadata(cfg.dataset_repo_id, root=cfg.dataset_root)
    pt_policy, preprocessor, postprocessor = _load_upstream_smolvla(cfg, ds_meta)
    fps = ds_meta.fps
    chunk_size = pt_policy.config.chunk_size
    delta_timestamps = {ACTION: [i / fps for i in range(chunk_size)]}

    if cfg.streaming and cfg.cache_vision:
        raise ValueError("--streaming cannot be combined with --cache_vision")
    dataset = build_lerobot_dataset(
        cfg.dataset_repo_id,
        root=cfg.dataset_root,
        episodes=cfg.episodes,
        delta_timestamps=delta_timestamps,
        streaming=cfg.streaming,
        seed=cfg.seed,
    )
    eff_bs = cfg.batch_size * cfg.grad_accum_steps
    frames_lbl = "streaming" if cfg.streaming else str(len(dataset))
    print(
        f"[train] dataset={cfg.dataset_repo_id} frames={frames_lbl} episodes={cfg.episodes or 'all'} "
        f"chips={cfg.chips} micro_bs={cfg.batch_size} grad_accum={cfg.grad_accum_steps} eff_bs={eff_bs} "
        f"lora_rank={cfg.lora_rank}"
    )

    rabc_weighter = None
    if cfg.rabc_score_name:
        rabc_weighter = build_rabc_weighter(
            dataset,
            cfg.rabc_score_name,
            signal_name=cfg.rabc_signal,
            chunk_size=chunk_size,
            kappa=cfg.rabc_kappa,
        )

    out_root = Path(cfg.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    jsonl_path = Path(cfg.log_jsonl) if cfg.log_jsonl else (out_root / "metrics.jsonl")
    metrics_logger = MetricsLogger(
        jsonl_path=jsonl_path,
        trackio_project=cfg.trackio_project,
        wandb_project=cfg.wandb_project,
        run_name=out_root.name,
        config=asdict(cfg),
    )

    mesh_shape = (1, cfg.chips)
    ttml.open_device_mesh(ttml.Mesh(mesh_shape, ("tp", "dp")))
    online_tt_vision: Optional[SigLIPVisionTTNN] = None
    orig_embed_image = None
    try:
        mesh = ttml.mesh()
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        dp_mapper = mesh.axis_mapper("dp", tdim=0) if cfg.chips > 1 else None
        loss_composer = (
            ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0) if cfg.chips > 1 else None
        )

        cached_samples = None
        loader_iter = None
        if cfg.cache_vision:
            cache_path = Path(cfg.cache_file) if cfg.cache_file else None
            if cache_path is not None and cache_path.is_file():
                t0 = time.perf_counter()
                cached_samples = torch.load(cache_path, weights_only=False)
                print(
                    f"[cache_vision] Loaded {len(cached_samples)} cached samples from {cache_path} "
                    f"in {time.perf_counter()-t0:.2f}s"
                )
            else:
                tt_vis_cache = SigLIPVisionTTNN.from_smolvla_policy(pt_policy, device=dev) if cfg.use_tt_vision else None
                try:
                    cached_samples = _precompute_frozen_vision_cache(
                        pt_policy,
                        preprocessor,
                        dataset,
                        max_samples=cfg.max_cached_samples,
                        seed=cfg.seed,
                        tt_vision=tt_vis_cache,
                    )
                finally:
                    if tt_vis_cache is not None:
                        tt_vis_cache.deallocate()
                if cache_path is not None:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(cached_samples, cache_path)
                    print(f"[cache_vision] Saved cache to {cache_path}")
        else:
            if cfg.use_tt_vision:
                online_tt_vision = SigLIPVisionTTNN.from_smolvla_policy(pt_policy, device=dev)
                vwe = pt_policy.model.vlm_with_expert
                orig_embed_image = vwe.embed_image
                vwe.embed_image = lambda _img, _tv=online_tt_vision: _tv(_img)
            loader_iter = make_infinite_dataloader(
                dataset,
                cfg.batch_size,
                streaming=cfg.streaming,
                num_workers=cfg.num_workers,
            )

        tt_cfg = SmolVLATTMLConfig.from_smolvla_policy(pt_policy)
        tt_model = SmolVLAFlowMatchingTTML(tt_cfg)
        tt_model.load_from_smolvla_policy(pt_policy)

        run_model = tt_model
        if cfg.lora_rank > 0:
            run_model = tt_model.inject_vlm_lora(rank=cfg.lora_rank, alpha=cfg.lora_alpha)
        run_model.train()

        trainable = tt_model.trainable_parameters()
        n_trainable = sum(int(np.prod(t.shape())) for t in trainable.values())
        n_total = sum(int(np.prod(t.shape())) for t in tt_model.parameters().values())
        print(f"[train] TTML params: trainable={n_trainable:,} / total={n_total:,} ({100.0*n_trainable/n_total:.1f}%)")

        opt_cfg = ttml.optimizers.AdamWConfig.make(
            lr=cfg.lr,
            beta1=0.9,
            beta2=0.999,
            epsilon=1e-8,
            weight_decay=cfg.weight_decay,
            stochastic_rounding=True,
        )
        opt = ttml.optimizers.AdamW(trainable, opt_cfg)

        start_step = 0
        if cfg.resume_from:
            start_step = load_training_state(
                cfg.resume_from,
                trainable_params=trainable,
                optimizer=opt,
                rng=rng,
            )

        loss_history: List[float] = []
        device_step_times: List[float] = []
        wall_step_times: List[float] = []

        t_train_start = time.perf_counter()
        for step in range(start_step, cfg.steps):
            t_wall0 = time.perf_counter()
            cur_lr = _cosine_lr(step, cfg.steps, cfg.lr, cfg.min_lr, cfg.warmup_steps)
            opt.set_lr(cur_lr)

            opt.zero_grad()
            step_loss_sum = 0.0
            dev_dt_accum = 0.0
            rabc_weight_sum = 0.0
            rabc_zero_sum = 0
            rabc_total_n = 0

            for _micro in range(cfg.grad_accum_steps):
                sample_weights_np = None
                if cached_samples is not None:
                    b_idx = rng.integers(0, len(cached_samples), size=cfg.batch_size)
                    if rabc_weighter is not None:
                        g_ids = torch.tensor(
                            [int(cached_samples[int(i)].get("index", int(i))) for i in b_idx],
                            dtype=torch.long,
                        )
                        w_t, r_stats = rabc_weighter.compute_batch_weights({"index": g_ids})
                        sample_weights_np = w_t.cpu().numpy()
                        rabc_weight_sum += float(r_stats["mean_weight"]) * cfg.batch_size
                        rabc_zero_sum += int(r_stats["num_zero_weight"])
                        rabc_total_n += cfg.batch_size
                    inputs = _build_step_inputs_from_cache(
                        cached_samples,
                        b_idx,
                        pt_policy,
                        rng,
                        dp_mapper=dp_mapper,
                        sample_weights=sample_weights_np,
                    )
                else:
                    raw_batch = next(loader_iter)
                    if rabc_weighter is not None:
                        w_t, r_stats = rabc_weighter.compute_batch_weights(raw_batch)
                        sample_weights_np = w_t.cpu().numpy()
                        rabc_weight_sum += float(r_stats["mean_weight"]) * cfg.batch_size
                        rabc_zero_sum += int(r_stats["num_zero_weight"])
                        rabc_total_n += cfg.batch_size
                    proc_batch = preprocessor(raw_batch)
                    inputs = extract_frozen_prefix_inputs(
                        pt_policy,
                        proc_batch,
                        dp_mapper=dp_mapper,
                        sample_weights=sample_weights_np,
                    )

                t_dev0 = time.perf_counter()
                v_pred = run_model(
                    frozen_prefix_embs=inputs["frozen_prefix_embs"],
                    state=inputs["state"],
                    noisy_actions=inputs["noisy_actions"],
                    time_emb=inputs["time_emb"],
                    mask_joint=inputs["mask_joint"],
                    mask_prefix=inputs["mask_prefix"],
                    mask_cross=inputs["mask_cross"],
                    cos_joint=inputs["cos_joint"],
                    sin_joint=inputs["sin_joint"],
                    cos_prefix=inputs["cos_prefix"],
                    sin_prefix=inputs["sin_prefix"],
                    cos_exp_local=inputs["cos_exp_local"],
                    sin_exp_local=inputs["sin_exp_local"],
                    prefix_pad_tail=inputs["prefix_pad_tail"],
                )
                loss = masked_mse_loss(
                    v_pred,
                    inputs["target_velocity"],
                    inputs["loss_mask"],
                    valid_count=inputs["valid_count_per_shard"],
                )
                loss_for_bwd = (
                    loss
                    if cfg.grad_accum_steps == 1
                    else ttml.ops.binary.mul(loss, 1.0 / float(cfg.grad_accum_steps))
                )
                loss_for_bwd.backward(False)
                ttml.autograd.AutoContext.get_instance().reset_graph()
                dev_dt_accum += time.perf_counter() - t_dev0

                if loss_composer is not None:
                    micro_loss = float(np.mean(loss.to_numpy(ttnn.DataType.FLOAT32, composer=loss_composer).reshape(-1)))
                else:
                    micro_loss = float(loss.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
                step_loss_sum += micro_loss

            t_opt0 = time.perf_counter()
            if cfg.chips > 1:
                ttml.sync_gradients(trainable)
            if cfg.grad_clip_norm > 0:
                ttml.core.clip_grad_norm(trainable, cfg.grad_clip_norm)
            opt.step()
            dev_dt = dev_dt_accum + (time.perf_counter() - t_opt0)
            wall_dt = time.perf_counter() - t_wall0

            loss_val = step_loss_sum / float(cfg.grad_accum_steps)
            loss_history.append(loss_val)
            device_step_times.append(dev_dt)
            wall_step_times.append(wall_dt)

            step_metrics: Dict[str, Any] = {
                "loss": loss_val,
                "lr": cur_lr,
                "dev_ms": dev_dt * 1000.0,
                "wall_ms": wall_dt * 1000.0,
                "samples_per_sec_dev": eff_bs / max(dev_dt, 1e-9),
                "samples_per_sec_wall": eff_bs / max(wall_dt, 1e-9),
                "effective_batch_size": eff_bs,
            }
            if rabc_weighter is not None and rabc_total_n > 0:
                step_metrics["rabc_mean_weight"] = rabc_weight_sum / float(rabc_total_n)
                step_metrics["rabc_zero_frac"] = rabc_zero_sum / float(rabc_total_n)
            metrics_logger.log(step + 1, step_metrics)

            if step == start_step or (step + 1) % cfg.log_interval == 0 or step == cfg.steps - 1:
                rabc_str = (
                    f" rabc_w={step_metrics['rabc_mean_weight']:.3f}"
                    if "rabc_mean_weight" in step_metrics
                    else ""
                )
                print(
                    f"[step {step+1:4d}/{cfg.steps}] loss={loss_val:.5f} lr={cur_lr:.2e}{rabc_str} "
                    f"dev={dev_dt*1000:.1f}ms wall={wall_dt*1000:.1f}ms "
                    f"({eff_bs / wall_dt:.1f} samples/s)"
                )

            if cfg.save_freq > 0 and (step + 1) % cfg.save_freq == 0 and (step + 1) < cfg.steps:
                ckpt_step_dir = out_root / f"checkpoint_step_{step + 1:06d}"
                save_training_state(
                    ckpt_step_dir,
                    step=step + 1,
                    trainable_params=trainable,
                    optimizer=opt,
                    chips=cfg.chips,
                    rng=rng,
                    extra_meta={"model": "smolvla", "loss": loss_val},
                )
                if cfg.save_checkpoint:
                    _export_smolvla_checkpoint(
                        ckpt_step_dir / "pretrained_model",
                        tt_model,
                        pt_policy,
                        preprocessor,
                        postprocessor,
                    )
                print(f"[train] Saved periodic checkpoint at step {step + 1} to {ckpt_step_dir}")

        total_wall = time.perf_counter() - t_train_start

        max_shard_diff = 0.0
        if cfg.chips > 1:
            param_composer = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0)
            for name, p in list(trainable.items())[:8]:
                shards = p.to_numpy(ttnn.DataType.FLOAT32, composer=param_composer)
                chunk = shards.shape[0] // cfg.chips
                ref = shards[:chunk]
                for c in range(1, cfg.chips):
                    diff = float(np.max(np.abs(ref - shards[c * chunk : (c + 1) * chunk])))
                    max_shard_diff = max(max_shard_diff, diff)
            print(f"[train] 4-chip parameter replication max_diff={max_shard_diff:.6f}")

        export_dir = out_root / "pretrained_model"
        if cfg.save_checkpoint:
            _export_smolvla_checkpoint(export_dir, tt_model, pt_policy, preprocessor, postprocessor)
            save_training_state(
                out_root,
                step=cfg.steps,
                trainable_params=trainable,
                optimizer=opt,
                chips=cfg.chips,
                rng=rng,
                extra_meta={"model": "smolvla", "final_loss": loss_history[-1] if loss_history else None},
            )
            print(f"[train] Saved native LeRobot checkpoint & resumable training state to {out_root}")

        export_verified = False
        if cfg.save_checkpoint and cfg.verify_export:
            reloaded = SmolVLAPolicy.from_pretrained(export_dir)
            reloaded.eval()
            sample0 = next(iter(dataset)) if cfg.streaming else dataset[0]
            raw0 = torch.utils.data.default_collate([sample0])
            proc0 = preprocessor(raw0)
            with torch.no_grad():
                action_pred = reloaded.select_action(proc0)
            assert torch.isfinite(action_pred).all(), "Reloaded SmolVLAPolicy produced non-finite action!"
            export_verified = True
            print(
                f"[train] Unmodified SmolVLAPolicy.from_pretrained verified! "
                f"select_action shape={tuple(action_pred.shape)} sample={action_pred[0].numpy().round(3).tolist()}"
            )

        steady_slice = min(3, max(0, len(device_step_times) - 1))
        steady_dev_ms = 1000.0 * float(np.median(device_step_times[steady_slice:])) if device_step_times else 0.0
        steady_wall_ms = 1000.0 * float(np.median(wall_step_times[steady_slice:])) if wall_step_times else 0.0
        summary = {
            "config": asdict(cfg),
            "start_step": start_step,
            "completed_steps": cfg.steps,
            "effective_batch_size": eff_bs,
            "loss_history": loss_history,
            "initial_loss": float(np.mean(loss_history[: min(5, len(loss_history))])) if loss_history else None,
            "final_loss": float(np.mean(loss_history[-min(5, len(loss_history)) :])) if loss_history else None,
            "steady_device_step_ms": steady_dev_ms,
            "steady_wall_step_ms": steady_wall_ms,
            "steady_samples_per_sec_device": eff_bs / (steady_dev_ms / 1000.0) if steady_dev_ms > 0 else 0.0,
            "steady_samples_per_sec_wall": eff_bs / (steady_wall_ms / 1000.0) if steady_wall_ms > 0 else 0.0,
            "total_wall_s": total_wall,
            "max_shard_diff": max_shard_diff,
            "export_verified": export_verified,
            "rabc_stats": rabc_weighter.get_stats() if rabc_weighter is not None else None,
            "metrics_jsonl": str(jsonl_path),
        }
        (out_root / "train_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[train] Summary: {json.dumps({k: v for k, v in summary.items() if k != 'loss_history'}, indent=2)}")
        return summary
    finally:
        metrics_logger.close()
        if orig_embed_image is not None:
            pt_policy.model.vlm_with_expert.embed_image = orig_embed_image
        if online_tt_vision is not None:
            online_tt_vision.deallocate()
        ttml.close_device_mesh()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SmolVLA on Tenstorrent Blackhole via tt-train (ttml)")
    parser.add_argument("--dataset.repo_id", dest="dataset_repo_id", default="lerobot/svla_so101_pickplace")
    parser.add_argument("--dataset.root", dest="dataset_root", default=None)
    parser.add_argument("--policy.path", dest="policy_path", default="lerobot/smolvla_base")
    parser.add_argument("--episodes", type=str, default=None, help="Comma-separated episode indices, e.g. 0,1,2")
    parser.add_argument("--output_dir", default="outputs/smolvla_ttml")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min_lr", type=float, default=2.5e-6)
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--weight_decay", type=float, default=1e-10)
    parser.add_argument("--grad_clip_norm", type=float, default=10.0)
    parser.add_argument("--lora_rank", type=int, default=0)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--chips", type=int, choices=[1, 4], default=1)
    parser.add_argument("--streaming", action="store_true", help="Stream dataset via StreamingLeRobotDataset")
    parser.add_argument("--cache_vision", action="store_true")
    parser.add_argument("--cache_file", type=str, default=None)
    parser.add_argument("--max_cached_samples", type=int, default=256)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rename_map", type=str, default=None)
    parser.add_argument("--empty_cameras", type=int, default=0)
    parser.add_argument("--no_tt_vision", action="store_true")
    parser.add_argument("--rabc_score_name", type=str, default=None, help="Native dataset score name for RA-BC weighting")
    parser.add_argument("--rabc_signal", type=str, default=None, help="Progress signal column in scores/<name>.parquet")
    parser.add_argument("--rabc_kappa", type=float, default=0.01)
    parser.add_argument("--save_freq", type=int, default=0, help="Save periodic resumable checkpoint every N steps")
    parser.add_argument("--resume_from", type=str, default=None, help="Resume weights, AdamW state, step & RNG from dir")
    parser.add_argument("--log_jsonl", type=str, default=None, help="Path for JSONL step metrics log")
    parser.add_argument("--trackio_project", type=str, default=None)
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--no_save", action="store_true")
    parser.add_argument("--no_verify_export", action="store_true")
    args = parser.parse_args()

    episodes = [int(x.strip()) for x in args.episodes.split(",") if x.strip()] if args.episodes else None
    policy_path = None if args.policy_path.lower() in ("none", "") else args.policy_path
    rename_map = json.loads(args.rename_map) if args.rename_map else None

    cfg = SmolVLATrainConfig(
        dataset_repo_id=args.dataset_repo_id,
        dataset_root=args.dataset_root,
        policy_path=policy_path,
        episodes=episodes,
        output_dir=args.output_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        chips=args.chips,
        streaming=args.streaming,
        cache_vision=args.cache_vision,
        cache_file=args.cache_file,
        max_cached_samples=args.max_cached_samples,
        log_interval=args.log_interval,
        seed=args.seed,
        rename_map=rename_map,
        empty_cameras=args.empty_cameras,
        use_tt_vision=not args.no_tt_vision,
        rabc_score_name=args.rabc_score_name,
        rabc_signal=args.rabc_signal,
        rabc_kappa=args.rabc_kappa,
        save_freq=args.save_freq,
        resume_from=args.resume_from,
        log_jsonl=args.log_jsonl,
        trackio_project=args.trackio_project,
        wandb_project=args.wandb_project,
        save_checkpoint=not args.no_save,
        verify_export=not args.no_verify_export,
    )
    train_smolvla_ttml(cfg)


if __name__ == "__main__":
    main()
