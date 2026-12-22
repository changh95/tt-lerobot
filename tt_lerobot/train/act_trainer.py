"""End-to-end ACT (Action Chunking Transformer) training on Tenstorrent Blackhole via tt-train (ttml).

Supports:
  - Unmodified upstream ``LeRobotDataset`` v3 (``lerobot/pusht``, ``lerobot/svla_so101_pickplace``,
    ALOHA, SO-101, or any custom dataset)
  - 1-chip (``--chips 1``) and 4-chip QuietBox 2 DDP (``--chips 4``, ``bh_1_4_line_ring.textproto``)
  - Optional ``--cache_vision``: precomputes frozen ImageNet ResNet18 ``layer4`` spatial features
    across the dataset once into RAM (e.g., all 25,650 PushT frames in ~15 s!) so Blackhole runs
    at pure Tensix speed (>1,000 samples/s on 4 chips!)
  - ``--replace_final_stride_with_dilation`` for 4x finer spatial resolution (e.g. 6x6 = 36 tokens
    on 96x96 PushT images)
  - Production features: RABC (``--rabc_score_name``), ``--grad_accum_steps``, ``--save_freq``,
    exact AdamW ``--resume_from``, and JSONL / Trackio / WandB logging
  - Native LeRobot ``ACTPolicy`` checkpoint export loadable directly by ``tt-lerobot-eval``,
    ``tt-lerobot-policy-server``, ``lerobot-eval``, and ``lerobot-rollout``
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
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.processor import rename_stats
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE
from lerobot.utils.feature_utils import dataset_to_policy_features

from tt_lerobot.models.act_ttml import (
    ACTTTML,
    ACTTTMLConfig,
    act_total_loss,
    backward_act_backbone,
    extract_act_inputs,
)
from tt_lerobot.ops.attention import make_attention_mask_tensor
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
class ACTTrainConfig:
    dataset_repo_id: str = "lerobot/pusht"
    dataset_root: Optional[str] = None
    policy_path: Optional[str] = None
    episodes: Optional[List[int]] = None
    output_dir: str = "outputs/act_ttml"
    steps: int = 2000
    batch_size: int = 64  # Global micro-batch size (divisible by chips)
    grad_accum_steps: int = 1
    lr: float = 1e-4
    min_lr: float = 1e-5
    warmup_steps: int = 100
    weight_decay: float = 1e-4
    grad_clip_norm: float = 10.0
    # ACT architecture knobs
    chunk_size: int = 32
    n_action_steps: int = 8
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    n_encoder_layers: int = 4
    n_decoder_layers: int = 1
    n_vae_encoder_layers: int = 4
    latent_dim: int = 32
    use_vae: bool = True
    kl_weight: float = 10.0
    dropout: float = 0.1
    pre_norm: bool = False
    vision_backbone: str = "resnet18"
    replace_final_stride_with_dilation: bool = False
    temporal_ensemble_coeff: Optional[float] = None
    train_backbone: bool = False
    lr_backbone: float = 5e-5
    preload_images: bool = False
    # Hardware & data
    chips: int = 1
    streaming: bool = False
    cache_vision: bool = False
    cache_file: Optional[str] = None
    max_cached_samples: int = 0  # 0 = cache ENTIRE dataset!
    num_workers: int = 4
    log_interval: int = 50
    seed: int = 42
    rename_map: Optional[Dict[str, str]] = None
    # Production features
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


def _load_upstream_act(
    train_cfg: ACTTrainConfig,
    ds_meta: LeRobotDatasetMetadata,
) -> Tuple[ACTPolicy, Any, Any]:
    rename_map = train_cfg.rename_map or {}
    if train_cfg.policy_path:
        policy_cfg = ACTConfig.from_pretrained(train_cfg.policy_path)
        policy_cfg.device = "cpu"
        policy_cfg.pretrained_path = train_cfg.policy_path
    else:
        n_action_steps = 1 if train_cfg.temporal_ensemble_coeff is not None else train_cfg.n_action_steps
        backbone_weights_map = {
            "resnet18": "ResNet18_Weights.IMAGENET1K_V1",
            "resnet34": "ResNet34_Weights.IMAGENET1K_V1",
            "resnet50": "ResNet50_Weights.IMAGENET1K_V1",
            "resnet101": "ResNet101_Weights.IMAGENET1K_V1",
        }
        policy_cfg = ACTConfig(
            chunk_size=train_cfg.chunk_size,
            n_action_steps=n_action_steps,
            dim_model=train_cfg.dim_model,
            n_heads=train_cfg.n_heads,
            dim_feedforward=train_cfg.dim_feedforward,
            n_encoder_layers=train_cfg.n_encoder_layers,
            n_decoder_layers=train_cfg.n_decoder_layers,
            n_vae_encoder_layers=train_cfg.n_vae_encoder_layers,
            latent_dim=train_cfg.latent_dim,
            use_vae=train_cfg.use_vae,
            kl_weight=train_cfg.kl_weight,
            dropout=train_cfg.dropout,
            pre_norm=train_cfg.pre_norm,
            vision_backbone=train_cfg.vision_backbone,
            pretrained_backbone_weights=backbone_weights_map.get(train_cfg.vision_backbone, "DEFAULT"),
            replace_final_stride_with_dilation=train_cfg.replace_final_stride_with_dilation,
            temporal_ensemble_coeff=train_cfg.temporal_ensemble_coeff,
            device="cpu",
        )

    ds_policy_feats = dataset_to_policy_features(ds_meta.features)
    renamed_ds_feats = {rename_map.get(k, k): v for k, v in ds_policy_feats.items()}
    policy_cfg.output_features = {k: v for k, v in renamed_ds_feats.items() if v.type is FeatureType.ACTION}
    policy_cfg.input_features = {k: v for k, v in renamed_ds_feats.items() if k not in policy_cfg.output_features}

    policy = make_policy(cfg=policy_cfg, ds_meta=ds_meta, rename_map=rename_map)
    policy.float().eval()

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


def _precompute_act_resnet_cache(
    pt_policy: ACTPolicy,
    preprocessor: Any,
    dataset: LeRobotDataset,
    max_samples: int,
    seed: int,
    num_workers: int = 4,
) -> Dict[str, np.ndarray]:
    """Precompute frozen ResNet18 ``layer4`` spatial features + normalized states/actions into compact numpy arrays."""
    cfg = pt_policy.config
    m = pt_policy.model
    total = len(dataset)
    n = min(total, max_samples) if max_samples > 0 else total

    if n < total:
        rng = np.random.default_rng(seed)
        subset_idx = rng.choice(total, size=n, replace=False).tolist()
        ds_iter = torch.utils.data.Subset(dataset, subset_idx)
    else:
        ds_iter = dataset

    print(f"[act cache_vision] Precomputing frozen {cfg.vision_backbone} features for {n} samples (of {total})...")
    t0 = time.perf_counter()
    loader = DataLoader(ds_iter, batch_size=128, shuffle=False, num_workers=num_workers, drop_last=False)

    all_cam_feats: List[np.ndarray] = []
    cam_pos_np: Optional[np.ndarray] = None
    all_states: List[np.ndarray] = []
    all_env_states: List[np.ndarray] = []
    all_actions: List[np.ndarray] = []
    all_pads: List[np.ndarray] = []
    all_indices: List[np.ndarray] = []

    with torch.no_grad():
        for raw_batch in loader:
            g_idx = raw_batch.get("index")
            batch = preprocessor(raw_batch)
            bsize = int(batch[ACTION].shape[0])

            if cfg.image_features:
                feat_list = []
                pos_list = []
                for k in cfg.image_features:
                    fmap = m.backbone(batch[k])["feature_map"]
                    b_, c_, h_, w_ = fmap.shape
                    feat_list.append(fmap.float().permute(0, 2, 3, 1).reshape(b_, h_ * w_, c_))
                    if cam_pos_np is None:
                        pos2d = m.encoder_cam_feat_pos_embed(fmap).to(dtype=torch.float32)
                        pos_list.append(pos2d.permute(0, 2, 3, 1).reshape(1, h_ * w_, pos2d.shape[1]))
                all_cam_feats.append(torch.cat(feat_list, dim=1).cpu().numpy().astype(np.float16))
                if cam_pos_np is None:
                    cam_pos_np = torch.cat(pos_list, dim=1).cpu().numpy().astype(np.float32)

            if cfg.robot_state_feature:
                all_states.append(batch[OBS_STATE].float().cpu().numpy().astype(np.float32))
            if cfg.env_state_feature:
                all_env_states.append(batch[OBS_ENV_STATE].float().cpu().numpy().astype(np.float32))
            all_actions.append(batch[ACTION].float().cpu().numpy().astype(np.float32))
            pad_t = batch.get("action_is_pad")
            if pad_t is not None:
                all_pads.append(pad_t.bool().cpu().numpy())
            else:
                all_pads.append(np.zeros((bsize, cfg.chunk_size), dtype=bool))
            if g_idx is not None:
                all_indices.append(g_idx.cpu().numpy().astype(np.int64))
            else:
                all_indices.append(np.arange(bsize, dtype=np.int64))

    cache: Dict[str, np.ndarray] = {
        "actions": np.concatenate(all_actions, axis=0),
        "action_is_pad": np.concatenate(all_pads, axis=0),
        "index": np.concatenate(all_indices, axis=0),
    }
    if all_cam_feats:
        cache["cam_features"] = np.concatenate(all_cam_feats, axis=0)
        assert cam_pos_np is not None
        cache["cam_pos_embed"] = cam_pos_np
    if all_states:
        cache["state"] = np.concatenate(all_states, axis=0)
    if all_env_states:
        cache["env_state"] = np.concatenate(all_env_states, axis=0)

    elapsed = time.perf_counter() - t0
    ram_mb = sum(v.nbytes for v in cache.values()) / (1024.0 * 1024.0)
    print(
        f"[act cache_vision] Cached {len(cache['actions'])} samples in {elapsed:.1f}s "
        f"({len(cache['actions'])/elapsed:.1f} samples/s, {ram_mb:.1f} MB RAM)"
    )
    return cache


def _preload_act_normalized_dataset(
    pt_policy: ACTPolicy,
    preprocessor: Any,
    dataset: LeRobotDataset,
    max_samples: int,
    seed: int,
    num_workers: int = 4,
) -> Dict[str, Any]:
    """Preload normalized images (fp16), states, and actions into RAM for fast live ``--train_backbone``."""
    cfg = pt_policy.config
    total = len(dataset)
    n = min(total, max_samples) if max_samples > 0 else total
    if n < total:
        rng = np.random.default_rng(seed)
        ds_iter = torch.utils.data.Subset(dataset, rng.choice(total, size=n, replace=False).tolist())
    else:
        ds_iter = dataset

    print(f"[act preload_images] Preloading {n} normalized samples (of {total}) into host RAM for live backbone training...")
    t0 = time.perf_counter()
    loader = DataLoader(ds_iter, batch_size=128, shuffle=False, num_workers=num_workers, drop_last=False)

    img_lists: Dict[str, List[np.ndarray]] = {k: [] for k in (cfg.image_features or {})}
    all_states: List[np.ndarray] = []
    all_env_states: List[np.ndarray] = []
    all_actions: List[np.ndarray] = []
    all_pads: List[np.ndarray] = []
    all_indices: List[np.ndarray] = []

    with torch.no_grad():
        for raw_batch in loader:
            g_idx = raw_batch.get("index")
            batch = preprocessor(raw_batch)
            bsize = int(batch[ACTION].shape[0])
            for k in img_lists:
                img_lists[k].append(batch[k].float().cpu().numpy().astype(np.float16))
            if cfg.robot_state_feature:
                all_states.append(batch[OBS_STATE].float().cpu().numpy().astype(np.float32))
            if cfg.env_state_feature:
                all_env_states.append(batch[OBS_ENV_STATE].float().cpu().numpy().astype(np.float32))
            all_actions.append(batch[ACTION].float().cpu().numpy().astype(np.float32))
            pad_t = batch.get("action_is_pad")
            all_pads.append(pad_t.bool().cpu().numpy() if pad_t is not None else np.zeros((bsize, cfg.chunk_size), dtype=bool))
            all_indices.append(g_idx.cpu().numpy().astype(np.int64) if g_idx is not None else np.arange(bsize, dtype=np.int64))

    preloaded: Dict[str, Any] = {
        "images": {k: np.concatenate(v, axis=0) for k, v in img_lists.items()},
        "actions": np.concatenate(all_actions, axis=0),
        "action_is_pad": np.concatenate(all_pads, axis=0),
        "index": np.concatenate(all_indices, axis=0),
    }
    if all_states:
        preloaded["state"] = np.concatenate(all_states, axis=0)
    if all_env_states:
        preloaded["env_state"] = np.concatenate(all_env_states, axis=0)

    ram_mb = (
        sum(arr.nbytes for arr in preloaded["images"].values())
        + sum(arr.nbytes for k, arr in preloaded.items() if k != "images")
    ) / (1024.0 * 1024.0)
    elapsed = time.perf_counter() - t0
    print(
        f"[act preload_images] Preloaded {len(preloaded['actions'])} samples in {elapsed:.1f}s "
        f"({len(preloaded['actions'])/elapsed:.1f} samples/s, {ram_mb:.1f} MB RAM)"
    )
    return preloaded


def _export_act_checkpoint(
    export_dir: Path,
    tt_model: ACTTTML,
    pt_policy: ACTPolicy,
    preprocessor: Any,
    postprocessor: Any,
) -> None:
    export_dir.mkdir(parents=True, exist_ok=True)
    tt_model.export_to_act_policy(pt_policy)
    pt_policy.save_pretrained(export_dir)
    preprocessor.save_pretrained(export_dir)
    postprocessor.save_pretrained(export_dir)


def train_act_ttml(cfg: ACTTrainConfig) -> Dict[str, Any]:
    """Run ACT training on 1 or 4 Blackhole chips and export native LeRobot ``ACTPolicy`` checkpoint."""
    if cfg.batch_size % cfg.chips != 0:
        raise ValueError(f"Global batch_size ({cfg.batch_size}) must be divisible by chips ({cfg.chips})")
    if cfg.grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {cfg.grad_accum_steps}")
    if cfg.train_backbone and cfg.cache_vision:
        raise ValueError("--train_backbone cannot be combined with --cache_vision; use --preload_images instead")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    ds_meta = LeRobotDatasetMetadata(cfg.dataset_repo_id, root=cfg.dataset_root)
    pt_policy, preprocessor, postprocessor = _load_upstream_act(cfg, ds_meta)
    fps = ds_meta.fps
    chunk_size = pt_policy.config.chunk_size
    delta_timestamps = {ACTION: [i / fps for i in range(chunk_size)]}

    if cfg.streaming and (cfg.cache_vision or cfg.preload_images):
        raise ValueError("--streaming cannot be combined with --cache_vision or --preload_images")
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
        f"[act-train] dataset={cfg.dataset_repo_id} frames={frames_lbl} episodes={cfg.episodes or 'all'} "
        f"chips={cfg.chips} micro_bs={cfg.batch_size} grad_accum={cfg.grad_accum_steps} eff_bs={eff_bs} "
        f"chunk={chunk_size} n_act={pt_policy.config.n_action_steps} dilation={cfg.replace_final_stride_with_dilation}"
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

    # Precompute ResNet cache OR preload normalized images BEFORE opening device mesh
    # so PyTorch DataLoader workers fork cleanly!
    cache_arrays: Optional[Dict[str, np.ndarray]] = None
    preloaded_data: Optional[Dict[str, Any]] = None
    if cfg.cache_vision:
        cache_path = Path(cfg.cache_file) if cfg.cache_file else None
        if cache_path is not None and cache_path.is_file():
            t0 = time.perf_counter()
            cache_arrays = dict(np.load(cache_path))
            print(f"[act cache_vision] Loaded {len(cache_arrays['actions'])} samples from {cache_path} in {time.perf_counter()-t0:.2f}s")
        else:
            cache_arrays = _precompute_act_resnet_cache(
                pt_policy,
                preprocessor,
                dataset,
                max_samples=cfg.max_cached_samples,
                seed=cfg.seed,
                num_workers=cfg.num_workers,
            )
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache_path, **cache_arrays)
                print(f"[act cache_vision] Saved cache to {cache_path}")
    elif cfg.preload_images:
        preloaded_data = _preload_act_normalized_dataset(
            pt_policy,
            preprocessor,
            dataset,
            max_samples=cfg.max_cached_samples,
            seed=cfg.seed,
            num_workers=cfg.num_workers,
        )

    ttml.open_device_mesh(ttml.Mesh((1, cfg.chips), ("tp", "dp")))
    try:
        mesh = ttml.mesh()
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        dp_mapper = mesh.axis_mapper("dp", tdim=0) if cfg.chips > 1 else None
        loss_composer = (
            ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0) if cfg.chips > 1 else None
        )
        grad_composer = (
            ttnn.ConcatMeshToTensor(dev, dim=0) if cfg.chips > 1 else None
        )

        loader_iter = None
        if cache_arrays is None and preloaded_data is None:
            loader_iter = make_infinite_dataloader(
                dataset,
                cfg.batch_size,
                streaming=cfg.streaming,
                num_workers=0,
            )

        tt_cfg = ACTTTMLConfig.from_act_policy(pt_policy)
        tt_model = ACTTTML(tt_cfg)
        tt_model.load_from_act_policy(pt_policy)
        tt_model.train()

        backbone_opt: Optional[torch.optim.Optimizer] = None
        backbone_params: List[torch.nn.Parameter] = []
        if cfg.train_backbone and pt_policy.config.image_features:
            pt_policy.model.backbone.train()
            backbone_params = [p for p in pt_policy.model.backbone.parameters() if p.requires_grad]
            backbone_opt = torch.optim.AdamW(
                backbone_params,
                lr=cfg.lr_backbone,
                weight_decay=cfg.weight_decay,
            )
            n_bb = sum(p.numel() for p in backbone_params)
            print(f"[act-train] Hybrid trainable host backbone ({cfg.vision_backbone}): {n_bb:,} params, lr_backbone={cfg.lr_backbone:.2e}")

        trainable = tt_model.trainable_parameters()
        n_trainable = sum(int(np.prod(t.shape())) for t in trainable.values())
        print(f"[act-train] TTML trainable params: {n_trainable:,}")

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
            start_step = load_training_state(cfg.resume_from, trainable_params=trainable, optimizer=opt, rng=rng)
            bb_state_path = Path(cfg.resume_from) / "backbone_state.pt"
            if backbone_opt is not None and bb_state_path.is_file():
                bb_st = torch.load(bb_state_path, weights_only=False)
                pt_policy.model.backbone.load_state_dict(bb_st["backbone"])
                backbone_opt.load_state_dict(bb_st["optimizer"])
                print(f"[act-train] Restored trainable backbone + optimizer from {bb_state_path}")

        # Static constant tensors for cached fast path (reused across every step — zero host rebuild!)
        static_cam_pos = None
        static_enc_mask = None
        static_dec_self_mask = None
        static_dec_cross_mask = None
        static_decoder_zeros = None
        static_zero_latent = None

        def _upload_arr(arr: np.ndarray, mapper=dp_mapper) -> ttml.autograd.Tensor:
            t = ttml.autograd.Tensor.from_numpy(
                np.array(arr, dtype=np.float32, copy=True, order="C"),
                ttnn.Layout.TILE,
                ttnn.DataType.BFLOAT16,
                mapper,
            )
            t.set_requires_grad(False)
            return t

        if cache_arrays is not None:
            n_cam_tok = int(cache_arrays["cam_features"].shape[1]) if "cam_features" in cache_arrays else 0
            if "cam_pos_embed" in cache_arrays:
                static_cam_pos = _upload_arr(cache_arrays["cam_pos_embed"][:, None, :, :], mapper=None)
            n_1d = 1 + (1 if tt_cfg.state_dim > 0 else 0) + (1 if tt_cfg.env_state_dim > 0 else 0)
            seq_enc = n_1d + n_cam_tok
            seq_dec = tt_cfg.chunk_size
            static_enc_mask = make_attention_mask_tensor(np.ones((cfg.batch_size, seq_enc, seq_enc), dtype=bool), mapper=dp_mapper)
            static_dec_self_mask = make_attention_mask_tensor(np.ones((cfg.batch_size, seq_dec, seq_dec), dtype=bool), mapper=dp_mapper)
            static_dec_cross_mask = make_attention_mask_tensor(np.ones((cfg.batch_size, seq_dec, seq_enc), dtype=bool), mapper=dp_mapper)
            static_decoder_zeros = _upload_arr(np.zeros((cfg.batch_size, 1, seq_dec, tt_cfg.dim_model), dtype=np.float32))
            static_zero_latent = _upload_arr(np.zeros((cfg.batch_size, 1, 1, tt_cfg.latent_dim), dtype=np.float32))

        loss_history: List[float] = []
        l1_history: List[float] = []
        device_step_times: List[float] = []
        wall_step_times: List[float] = []

        t_train_start = time.perf_counter()
        for step in range(start_step, cfg.steps):
            t_wall0 = time.perf_counter()
            cur_lr = _cosine_lr(step, cfg.steps, cfg.lr, cfg.min_lr, cfg.warmup_steps)
            opt.set_lr(cur_lr)
            if backbone_opt is not None:
                bb_min_lr = cfg.lr_backbone * (cfg.min_lr / max(cfg.lr, 1e-12))
                cur_bb_lr = _cosine_lr(step, cfg.steps, cfg.lr_backbone, bb_min_lr, cfg.warmup_steps)
                for pg in backbone_opt.param_groups:
                    pg["lr"] = cur_bb_lr
                backbone_opt.zero_grad(set_to_none=True)

            opt.zero_grad()
            step_loss_sum = 0.0
            step_l1_sum = 0.0
            step_kld_sum = 0.0
            dev_dt_accum = 0.0
            rabc_weight_sum = 0.0
            rabc_total_n = 0

            for _micro in range(cfg.grad_accum_steps):
                sample_weights_np = None
                if cache_arrays is not None:
                    b_idx = rng.integers(0, len(cache_arrays["actions"]), size=cfg.batch_size)
                    if rabc_weighter is not None:
                        g_ids = torch.from_numpy(cache_arrays["index"][b_idx].copy())
                        w_t, r_stats = rabc_weighter.compute_batch_weights({"index": g_ids})
                        sample_weights_np = w_t.cpu().numpy()
                        rabc_weight_sum += float(r_stats["mean_weight"]) * cfg.batch_size
                        rabc_total_n += cfg.batch_size

                    actions_np = cache_arrays["actions"][b_idx][:, None, :, :]
                    pad_np = cache_arrays["action_is_pad"][b_idx]
                    state_tt = _upload_arr(cache_arrays["state"][b_idx][:, None, None, :]) if "state" in cache_arrays else None
                    env_tt = _upload_arr(cache_arrays["env_state"][b_idx][:, None, None, :]) if "env_state" in cache_arrays else None
                    cam_tt = _upload_arr(cache_arrays["cam_features"][b_idx].astype(np.float32)[:, None, :, :]) if "cam_features" in cache_arrays else None

                    n_prefix = 2 if tt_cfg.state_dim > 0 else 1
                    valid_keys = np.concatenate([np.ones((cfg.batch_size, n_prefix), dtype=bool), ~pad_np], axis=1)
                    s_vae = valid_keys.shape[1]
                    vae_mask = make_attention_mask_tensor(
                        np.broadcast_to(valid_keys[:, None, :], (cfg.batch_size, s_vae, s_vae)).copy(),
                        mapper=dp_mapper,
                    )
                    eps_tt = _upload_arr(rng.standard_normal((cfg.batch_size, 1, 1, tt_cfg.latent_dim)).astype(np.float32))
                    loss_mask_np = np.broadcast_to((~pad_np).astype(np.float32)[:, None, :, None], actions_np.shape).copy()
                    loss_mask_np, valid_per_shard = apply_sample_weights_to_loss_mask(loss_mask_np, sample_weights_np, cfg.chips)
                    inputs = {
                        "state": state_tt,
                        "env_state": env_tt,
                        "cam_features": cam_tt,
                        "cam_pos_embed": static_cam_pos,
                        "decoder_zeros": static_decoder_zeros,
                        "enc_mask": static_enc_mask,
                        "dec_self_mask": static_dec_self_mask,
                        "dec_cross_mask": static_dec_cross_mask,
                        "zero_latent": static_zero_latent,
                        "actions": _upload_arr(actions_np),
                        "vae_mask": vae_mask,
                        "latent_eps": eps_tt,
                        "loss_mask": _upload_arr(loss_mask_np),
                        "valid_count_per_shard": valid_per_shard,
                    }
                elif preloaded_data is not None:
                    b_idx = rng.integers(0, len(preloaded_data["actions"]), size=cfg.batch_size)
                    if rabc_weighter is not None:
                        g_ids = torch.from_numpy(preloaded_data["index"][b_idx].copy())
                        w_t, r_stats = rabc_weighter.compute_batch_weights({"index": g_ids})
                        sample_weights_np = w_t.cpu().numpy()
                        rabc_weight_sum += float(r_stats["mean_weight"]) * cfg.batch_size
                        rabc_total_n += cfg.batch_size
                    proc_batch: Dict[str, torch.Tensor] = {
                        ACTION: torch.from_numpy(preloaded_data["actions"][b_idx].copy()),
                        "action_is_pad": torch.from_numpy(preloaded_data["action_is_pad"][b_idx].copy()),
                    }
                    for k, arr in preloaded_data["images"].items():
                        proc_batch[k] = torch.from_numpy(arr[b_idx].astype(np.float32, copy=True))
                    if "state" in preloaded_data:
                        proc_batch[OBS_STATE] = torch.from_numpy(preloaded_data["state"][b_idx].copy())
                    if "env_state" in preloaded_data:
                        proc_batch[OBS_ENV_STATE] = torch.from_numpy(preloaded_data["env_state"][b_idx].copy())
                    eps_np = rng.standard_normal((cfg.batch_size, tt_cfg.latent_dim)).astype(np.float32)
                    inputs = extract_act_inputs(
                        pt_policy,
                        proc_batch,
                        latent_eps=eps_np,
                        dp_mapper=dp_mapper,
                        sample_weights=sample_weights_np,
                        training=True,
                        train_backbone=cfg.train_backbone,
                    )
                else:
                    raw_batch = next(loader_iter)
                    if rabc_weighter is not None:
                        w_t, r_stats = rabc_weighter.compute_batch_weights(raw_batch)
                        sample_weights_np = w_t.cpu().numpy()
                        rabc_weight_sum += float(r_stats["mean_weight"]) * cfg.batch_size
                        rabc_total_n += cfg.batch_size
                    proc_batch = preprocessor(raw_batch)
                    eps_np = rng.standard_normal((cfg.batch_size, tt_cfg.latent_dim)).astype(np.float32)
                    inputs = extract_act_inputs(
                        pt_policy,
                        proc_batch,
                        latent_eps=eps_np,
                        dp_mapper=dp_mapper,
                        sample_weights=sample_weights_np,
                        training=True,
                        train_backbone=cfg.train_backbone,
                    )

                t_dev0 = time.perf_counter()
                actions_hat, mu, log_sigma_x2 = tt_model(
                    state=inputs["state"],
                    env_state=inputs["env_state"],
                    cam_features=inputs["cam_features"],
                    cam_pos_embed=inputs["cam_pos_embed"],
                    decoder_zeros=inputs["decoder_zeros"],
                    enc_mask=inputs["enc_mask"],
                    dec_self_mask=inputs["dec_self_mask"],
                    dec_cross_mask=inputs["dec_cross_mask"],
                    actions=inputs["actions"],
                    vae_mask=inputs["vae_mask"],
                    latent_eps=inputs["latent_eps"],
                    zero_latent=inputs["zero_latent"],
                )
                total_loss, l1_loss, kld_loss = act_total_loss(
                    actions_hat,
                    inputs["actions"],
                    inputs["loss_mask"],
                    inputs["valid_count_per_shard"],
                    mu,
                    log_sigma_x2,
                    latent_dim=tt_cfg.latent_dim,
                    kl_weight=tt_cfg.kl_weight,
                )
                loss_for_bwd = (
                    total_loss
                    if cfg.grad_accum_steps == 1
                    else ttml.ops.binary.mul(total_loss, 1.0 / float(cfg.grad_accum_steps))
                )
                loss_for_bwd.backward(False)
                if backbone_opt is not None and inputs.get("pt_fmaps"):
                    backward_act_backbone(
                        inputs["cam_features"],
                        inputs["pt_fmaps"],
                        chips=cfg.chips,
                        grad_composer=grad_composer,
                    )
                ttml.autograd.AutoContext.get_instance().reset_graph()
                dev_dt_accum += time.perf_counter() - t_dev0

                def _read_scalar(t: ttml.autograd.Tensor) -> float:
                    if loss_composer is not None:
                        return float(np.mean(t.to_numpy(ttnn.DataType.FLOAT32, composer=loss_composer).reshape(-1)))
                    return float(t.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])

                step_loss_sum += _read_scalar(total_loss)
                step_l1_sum += _read_scalar(l1_loss)
                step_kld_sum += _read_scalar(kld_loss) if kld_loss is not None else 0.0

            t_opt0 = time.perf_counter()
            if cfg.chips > 1:
                ttml.sync_gradients(trainable)
            if cfg.grad_clip_norm > 0:
                ttml.core.clip_grad_norm(trainable, cfg.grad_clip_norm)
            opt.step()
            if backbone_opt is not None:
                if cfg.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(backbone_params, cfg.grad_clip_norm)
                backbone_opt.step()
            dev_dt = dev_dt_accum + (time.perf_counter() - t_opt0)
            wall_dt = time.perf_counter() - t_wall0

            loss_val = step_loss_sum / float(cfg.grad_accum_steps)
            l1_val = step_l1_sum / float(cfg.grad_accum_steps)
            kld_val = step_kld_sum / float(cfg.grad_accum_steps)
            loss_history.append(loss_val)
            l1_history.append(l1_val)
            device_step_times.append(dev_dt)
            wall_step_times.append(wall_dt)

            step_metrics: Dict[str, Any] = {
                "loss": loss_val,
                "l1_loss": l1_val,
                "kld_loss": kld_val,
                "lr": cur_lr,
                "dev_ms": dev_dt * 1000.0,
                "wall_ms": wall_dt * 1000.0,
                "samples_per_sec_dev": eff_bs / max(dev_dt, 1e-9),
                "samples_per_sec_wall": eff_bs / max(wall_dt, 1e-9),
                "effective_batch_size": eff_bs,
            }
            if rabc_weighter is not None and rabc_total_n > 0:
                step_metrics["rabc_mean_weight"] = rabc_weight_sum / float(rabc_total_n)
            metrics_logger.log(step + 1, step_metrics)

            if step == start_step or (step + 1) % cfg.log_interval == 0 or step == cfg.steps - 1:
                print(
                    f"[step {step+1:5d}/{cfg.steps}] loss={loss_val:.4f} (l1={l1_val:.4f} kld={kld_val:.4f}) "
                    f"lr={cur_lr:.2e} dev={dev_dt*1000:.1f}ms wall={wall_dt*1000:.1f}ms "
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
                    extra_meta={"model": "act", "loss": loss_val, "l1_loss": l1_val},
                )
                if cfg.save_checkpoint:
                    _export_act_checkpoint(ckpt_step_dir / "pretrained_model", tt_model, pt_policy, preprocessor, postprocessor)
                if backbone_opt is not None:
                    torch.save(
                        {"backbone": pt_policy.model.backbone.state_dict(), "optimizer": backbone_opt.state_dict()},
                        ckpt_step_dir / "backbone_state.pt",
                    )
                print(f"[act-train] Saved periodic checkpoint at step {step + 1} to {ckpt_step_dir}")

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
            print(f"[act-train] 4-chip parameter replication max_diff={max_shard_diff:.6f}")

        export_dir = out_root / "pretrained_model"
        if cfg.save_checkpoint:
            _export_act_checkpoint(export_dir, tt_model, pt_policy, preprocessor, postprocessor)
            save_training_state(
                out_root,
                step=cfg.steps,
                trainable_params=trainable,
                optimizer=opt,
                chips=cfg.chips,
                rng=rng,
                extra_meta={"model": "act", "final_loss": loss_history[-1] if loss_history else None},
            )
            if backbone_opt is not None:
                torch.save(
                    {"backbone": pt_policy.model.backbone.state_dict(), "optimizer": backbone_opt.state_dict()},
                    out_root / "backbone_state.pt",
                )
            print(f"[act-train] Saved native LeRobot ACTPolicy checkpoint & resumable state to {out_root}")

        export_verified = False
        if cfg.save_checkpoint and cfg.verify_export:
            reloaded = ACTPolicy.from_pretrained(export_dir)
            reloaded.eval()
            sample0 = next(iter(dataset)) if cfg.streaming else dataset[0]
            raw0 = torch.utils.data.default_collate([sample0])
            proc0 = preprocessor(raw0)
            with torch.no_grad():
                act_pred = reloaded.select_action(proc0)
            assert torch.isfinite(act_pred).all(), "Reloaded ACTPolicy produced non-finite action!"
            export_verified = True
            print(
                f"[act-train] Unmodified ACTPolicy.from_pretrained verified! "
                f"select_action shape={tuple(act_pred.shape)} sample={act_pred[0].numpy().round(3).tolist()}"
            )

        steady_slice = min(5, max(0, len(device_step_times) - 1))
        steady_dev_ms = 1000.0 * float(np.median(device_step_times[steady_slice:])) if device_step_times else 0.0
        steady_wall_ms = 1000.0 * float(np.median(wall_step_times[steady_slice:])) if wall_step_times else 0.0
        summary = {
            "config": asdict(cfg),
            "start_step": start_step,
            "completed_steps": cfg.steps,
            "effective_batch_size": eff_bs,
            "initial_loss": float(np.mean(loss_history[: min(5, len(loss_history))])) if loss_history else None,
            "final_loss": float(np.mean(loss_history[-min(5, len(loss_history)) :])) if loss_history else None,
            "initial_l1_loss": float(np.mean(l1_history[: min(5, len(l1_history))])) if l1_history else None,
            "final_l1_loss": float(np.mean(l1_history[-min(5, len(l1_history)) :])) if l1_history else None,
            "steady_device_step_ms": steady_dev_ms,
            "steady_wall_step_ms": steady_wall_ms,
            "steady_samples_per_sec_device": eff_bs / (steady_dev_ms / 1000.0) if steady_dev_ms > 0 else 0.0,
            "steady_samples_per_sec_wall": eff_bs / (steady_wall_ms / 1000.0) if steady_wall_ms > 0 else 0.0,
            "total_wall_s": total_wall,
            "max_shard_diff": max_shard_diff,
            "export_verified": export_verified,
            "metrics_jsonl": str(jsonl_path),
        }
        (out_root / "train_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[act-train] Summary: {json.dumps(summary, indent=2)}")
        return summary
    finally:
        metrics_logger.close()
        ttml.close_device_mesh()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LeRobot ACT policy on Tenstorrent Blackhole via ttml")
    parser.add_argument("--dataset.repo_id", dest="dataset_repo_id", default="lerobot/pusht")
    parser.add_argument("--dataset.root", dest="dataset_root", default=None)
    parser.add_argument("--policy.path", dest="policy_path", default=None)
    parser.add_argument("--episodes", type=str, default=None)
    parser.add_argument("--output_dir", default="outputs/act_ttml")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip_norm", type=float, default=10.0)
    parser.add_argument("--chunk_size", type=int, default=32)
    parser.add_argument("--n_action_steps", type=int, default=8)
    parser.add_argument("--dim_model", type=int, default=512)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--dim_feedforward", type=int, default=3200)
    parser.add_argument("--n_encoder_layers", type=int, default=4)
    parser.add_argument("--n_decoder_layers", type=int, default=1)
    parser.add_argument("--n_vae_encoder_layers", type=int, default=4)
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--no_vae", action="store_true")
    parser.add_argument("--kl_weight", type=float, default=10.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--pre_norm", action="store_true")
    parser.add_argument("--vision_backbone", default="resnet18")
    parser.add_argument("--replace_final_stride_with_dilation", action="store_true")
    parser.add_argument("--temporal_ensemble_coeff", type=float, default=None)
    parser.add_argument("--train_backbone", action="store_true", help="Jointly fine-tune ResNet backbone via hybrid host+Blackhole autograd")
    parser.add_argument("--lr_backbone", type=float, default=5e-5)
    parser.add_argument("--preload_images", action="store_true", help="Preload normalized images into RAM for fast live --train_backbone")
    parser.add_argument("--chips", type=int, choices=[1, 4], default=1)
    parser.add_argument("--streaming", action="store_true", help="Stream dataset via StreamingLeRobotDataset")
    parser.add_argument("--cache_vision", action="store_true")
    parser.add_argument("--cache_file", type=str, default=None)
    parser.add_argument("--max_cached_samples", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rename_map", type=str, default=None)
    parser.add_argument("--rabc_score_name", type=str, default=None)
    parser.add_argument("--rabc_signal", type=str, default=None)
    parser.add_argument("--rabc_kappa", type=float, default=0.01)
    parser.add_argument("--save_freq", type=int, default=0)
    parser.add_argument("--resume_from", type=str, default=None)
    parser.add_argument("--log_jsonl", type=str, default=None)
    parser.add_argument("--trackio_project", type=str, default=None)
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--no_save", action="store_true")
    parser.add_argument("--no_verify_export", action="store_true")
    args = parser.parse_args()

    episodes = [int(x.strip()) for x in args.episodes.split(",") if x.strip()] if args.episodes else None
    rename_map = json.loads(args.rename_map) if args.rename_map else None

    cfg = ACTTrainConfig(
        dataset_repo_id=args.dataset_repo_id,
        dataset_root=args.dataset_root,
        policy_path=args.policy_path,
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
        chunk_size=args.chunk_size,
        n_action_steps=args.n_action_steps,
        dim_model=args.dim_model,
        n_heads=args.n_heads,
        dim_feedforward=args.dim_feedforward,
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_layers=args.n_decoder_layers,
        n_vae_encoder_layers=args.n_vae_encoder_layers,
        latent_dim=args.latent_dim,
        use_vae=not args.no_vae,
        kl_weight=args.kl_weight,
        dropout=args.dropout,
        pre_norm=args.pre_norm,
        vision_backbone=args.vision_backbone,
        replace_final_stride_with_dilation=args.replace_final_stride_with_dilation,
        temporal_ensemble_coeff=args.temporal_ensemble_coeff,
        train_backbone=args.train_backbone,
        lr_backbone=args.lr_backbone,
        preload_images=args.preload_images,
        chips=args.chips,
        streaming=args.streaming,
        cache_vision=args.cache_vision,
        cache_file=args.cache_file,
        max_cached_samples=args.max_cached_samples,
        num_workers=args.num_workers,
        log_interval=args.log_interval,
        seed=args.seed,
        rename_map=rename_map,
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
    train_act_ttml(cfg)


if __name__ == "__main__":
    main()
