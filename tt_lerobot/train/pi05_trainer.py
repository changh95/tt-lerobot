"""End-to-end π0.5 (~3.3B) fine-tuning on Tenstorrent Blackhole via tt-train (ttml).

Supports:
  - Pretrained ``lerobot/pi05_base`` or ``lerobot/pi05_libero`` weights (14.47 GB safetensors,
    loaded cleanly into anonymous RAM per QuietBox 2 ADR-0004 guardrails)
  - Unmodified upstream ``LeRobotDataset`` v3 & ``PI05Policy`` pre/post processors
    (``Pi05PrepareStateTokenizerProcessorStep``, ``rename_stats``, ``--rename_map``, ``--empty_cameras``)
  - 1-chip (``--chips 1``) and 4-chip QuietBox 2 DDP (``--chips 4``, ``bh_1_4_line_ring.textproto``)
  - Gemma-300M AdaRMS Action Expert fine-tuning (``--lora_rank 0``) OR PaliGemma-2B VLM LoRA +
    Gemma-300M Action Expert fine-tuning (``--lora_rank 8``)
  - Training-time Real-Time Chunking (``--rtc_training_max_delay 8``) producing ``rtc_trained``
    checkpoints directly servable by ``lerobot-policy-server``
  - Optional ``--cache_vision`` mode (precomputes frozen SigLIP + PaliGemma token prefix once)
  - Native LeRobot checkpoint export (``save_pretrained`` + processor JSONs) loadable directly
    by unmodified ``PI05Policy.from_pretrained`` and ``changh95/tt-pi-0.5``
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
from lerobot.utils.feature_utils import dataset_to_policy_features
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy, _sample_training_rtc_prefix_mask
from lerobot.processor import rename_stats
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

from tt_lerobot.models.pi05_ttml import (
    PI05FlowMatchingTTML,
    PI05TTMLConfig,
    extract_pi05_inputs,
)
from tt_lerobot.models.siglip_ttnn import SigLIPVisionTTNN
from tt_lerobot.ops.attention import make_attention_mask_tensor
from tt_lerobot.ops.losses import masked_mse_loss
from tt_lerobot.ops.rope import build_hf_rope_cos_sin


@dataclass
class PI05TrainConfig:
    dataset_repo_id: str = "lerobot/svla_so101_pickplace"
    policy_path: Optional[str] = "lerobot/pi05_base"
    episodes: Optional[List[int]] = None
    output_dir: str = "outputs/pi05_ttml"
    steps: int = 100
    batch_size: int = 4  # Global batch size (must be divisible by chips)
    lr: float = 2.5e-5
    min_lr: float = 2.5e-6
    warmup_steps: int = 10
    weight_decay: float = 1e-10
    grad_clip_norm: float = 1.0
    lora_rank: int = 0  # 0 = frozen PaliGemma-2B + full Gemma-300M AdaRMS Expert; >0 = VLM LoRA + Expert
    lora_alpha: float = 16.0
    rtc_training_max_delay: int = 0
    knowledge_insulation: bool = False
    chips: int = 1  # 1 or 4 (P300_X2 1x4 ring DDP)
    cache_vision: bool = False
    cache_file: Optional[str] = None
    max_cached_samples: int = 128
    num_workers: int = 0
    log_interval: int = 20
    seed: int = 42
    rename_map: Optional[Dict[str, str]] = None
    empty_cameras: int = 0
    use_tt_vision: bool = True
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


def _ensure_quantile_stats(
    stats: Dict[str, Dict[str, Any]],
    dataset: LeRobotDataset,
    rename_map: Dict[str, str],
) -> Dict[str, Dict[str, Any]]:
    """Populate missing q01/q99 quantile stats for QUANTILES normalization (used by π0.5)."""
    inv_rename = {v: k for k, v in rename_map.items()}
    augmented = {k: dict(v) for k, v in stats.items()}
    hf_ds = dataset.hf_dataset
    for key in ("observation.state", "action"):
        if key not in augmented:
            continue
        if "q01" in augmented[key] and "q99" in augmented[key]:
            continue
        src_key = inv_rename.get(key, key)
        if src_key in hf_ds.column_names:
            arr = np.asarray(hf_ds[src_key], dtype=np.float32)
            augmented[key]["q01"] = np.quantile(arr, 0.01, axis=0).astype(np.float32)
            augmented[key]["q99"] = np.quantile(arr, 0.99, axis=0).astype(np.float32)
            print(f"[pi05-train] Computed missing q01/q99 stats for '{key}' from {len(arr)} frames")
    return augmented


def _load_upstream_pi05(
    train_cfg: PI05TrainConfig,
    ds_meta: LeRobotDatasetMetadata,
    dataset: LeRobotDataset,
) -> Tuple[PI05Policy, Any, Any]:
    if train_cfg.policy_path:
        policy_cfg = PI05Config.from_pretrained(train_cfg.policy_path)
        policy_cfg.device = "cpu"
        policy_cfg.pretrained_path = train_cfg.policy_path
    else:
        policy_cfg = PI05Config(device="cpu", dtype=torch.float32)

    policy_cfg.freeze_vision_encoder = True
    policy_cfg.train_expert_only = train_cfg.lora_rank == 0
    policy_cfg.rtc_training_max_delay = train_cfg.rtc_training_max_delay
    rename_map = train_cfg.rename_map or {}
    # Sync input/output features to the target dataset (after rename_map) so exported
    # config.json matches the target robot's exact state/action dims and camera keys
    # for unmodified lerobot-policy-server admission.
    ds_policy_feats = dataset_to_policy_features(ds_meta.features)
    renamed_ds_feats = {rename_map.get(k, k): v for k, v in ds_policy_feats.items()}
    policy_cfg.output_features = {k: v for k, v in renamed_ds_feats.items() if v.type is FeatureType.ACTION}
    policy_cfg.input_features = {k: v for k, v in renamed_ds_feats.items() if k not in policy_cfg.output_features}
    policy_cfg.empty_cameras = train_cfg.empty_cameras

    policy = make_policy(cfg=policy_cfg, ds_meta=ds_meta, rename_map=rename_map)
    policy.float()
    policy.eval()

    renamed_stats = _ensure_quantile_stats(rename_stats(ds_meta.stats, rename_map), dataset, rename_map)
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


def _precompute_pi05_prefix_cache(
    pt_policy: PI05Policy,
    preprocessor,
    dataset: LeRobotDataset,
    max_samples: int,
    seed: int,
    *,
    tt_vision: Optional[SigLIPVisionTTNN] = None,
) -> List[Dict[str, np.ndarray]]:
    """Precompute frozen SigLIP + PaliGemma token prefix embeddings into host RAM."""
    from lerobot.policies.common.vla_utils import make_att_2d_masks

    m = pt_policy.model
    cfg = pt_policy.config
    rng = np.random.default_rng(seed)
    total = len(dataset)
    n = min(total, max_samples) if max_samples > 0 else total
    indices = rng.choice(total, size=n, replace=False) if n < total else np.arange(total)

    backend_lbl = "Blackhole ttnn SigLIP-SO400M" if tt_vision is not None else "CPU SigLIP-SO400M"
    print(f"[pi05 cache_vision] Precomputing frozen {backend_lbl} + PaliGemma prefix for {n} samples (of {total})...")
    t0 = time.perf_counter()
    cached: List[Dict[str, np.ndarray]] = []
    chunk_sz = 8 if tt_vision is not None else 4
    orig_embed_image = m.paligemma_with_expert.embed_image
    if tt_vision is not None:
        m.paligemma_with_expert.embed_image = lambda _img, **kw: tt_vision(_img).to(dtype=_img.dtype)
    try:
        with torch.no_grad():
            for start in range(0, len(indices), chunk_sz):
                batch_idx = indices[start : start + chunk_sz]
                items = [dataset[int(i)] for i in batch_idx]
                raw_batch = torch.utils.data.default_collate(items)
                batch = preprocessor(raw_batch)

                images, img_masks = pt_policy._preprocess_images(batch)
                states, state_masks = pt_policy._prepare_memory_states(batch)
                tokens = batch[OBS_LANGUAGE_TOKENS]
                masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
                actions = pt_policy.prepare_action(batch).float()
                actions_is_pad = batch.get("action_is_pad")
                bsize = actions.shape[0]

                prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(
                    images, img_masks, tokens, masks, states=states, state_masks=state_masks
                )
                prefix_fp16 = prefix_embs.float().cpu().numpy().astype(np.float16)

                seq_p = prefix_pad_masks.shape[1]
                seq_s = cfg.chunk_size
                suffix_pad = torch.ones((bsize, seq_s), dtype=torch.bool)
                suffix_att = torch.tensor([1] + [0] * (seq_s - 1), dtype=torch.bool)[None, :].expand(bsize, -1)
                full_pad = torch.cat([prefix_pad_masks, suffix_pad], dim=1)
                full_att = torch.cat([prefix_att_masks, suffix_att], dim=1)
                att_2d = make_att_2d_masks(full_pad, full_att).cpu().numpy()
                pos_ids = (torch.cumsum(full_pad, dim=1) - 1).clamp_min(0).cpu().numpy()

                actions_np = actions.cpu().numpy().astype(np.float32)
                pad_np = (
                    actions_is_pad.bool().cpu().numpy()
                    if actions_is_pad is not None
                    else np.zeros((bsize, seq_s), dtype=bool)
                )
                for j in range(bsize):
                    cached.append(
                        {
                            "prefix_embs": prefix_fp16[j],  # fp16 [S_p, 2048]
                            "actions": actions_np[j],  # fp32 [50, 32]
                            "action_is_pad": pad_np[j],  # bool [50]
                            "att_2d": att_2d[j],  # bool [S_p+50, S_p+50]
                            "pos_ids": pos_ids[j],  # int64 [S_p+50]
                            "seq_p": np.int32(seq_p),
                        }
                    )
    finally:
        m.paligemma_with_expert.embed_image = orig_embed_image
    elapsed = time.perf_counter() - t0
    print(f"[pi05 cache_vision] Cached {len(cached)} samples in {elapsed:.1f}s ({len(cached)/elapsed:.1f} samples/s)")
    return cached


def _build_pi05_inputs_from_cache(
    cache: List[Dict[str, np.ndarray]],
    batch_indices: np.ndarray,
    pt_policy: PI05Policy,
    rng: np.random.Generator,
    dp_mapper=None,
) -> Dict[str, Any]:
    from lerobot.policies.common.flow_matching import FlowConvention, make_flow_matching_inputs
    from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding

    cfg = pt_policy.config
    m = pt_policy.model
    bsize = len(batch_indices)
    seq_s = cfg.chunk_size
    seq_p = int(cache[int(batch_indices[0])]["seq_p"])

    prefix_np = np.stack([cache[int(i)]["prefix_embs"].astype(np.float32) for i in batch_indices], axis=0)
    actions_np = np.stack([cache[int(i)]["actions"] for i in batch_indices], axis=0)
    action_is_pad_np = np.stack([cache[int(i)]["action_is_pad"] for i in batch_indices], axis=0)
    att_2d = np.stack([cache[int(i)]["att_2d"] for i in batch_indices], axis=0)
    pos_ids = np.stack([cache[int(i)]["pos_ids"] for i in batch_indices], axis=0)

    noise = torch.from_numpy(rng.standard_normal(actions_np.shape).astype(np.float32))
    beta_t = rng.beta(1.5, 1.0, size=(bsize,)).astype(np.float32) * 0.999 + 0.001
    time_t = torch.from_numpy(beta_t)

    prefix_mask = None
    if cfg.rtc_training_max_delay > 0:
        prefix_mask = _sample_training_rtc_prefix_mask(bsize, seq_s, cfg.rtc_training_max_delay, torch.device("cpu"))

    x_t, u_t, model_time = make_flow_matching_inputs(
        torch.from_numpy(actions_np),
        noise,
        time_t,
        convention=FlowConvention.NOISE_AT_ONE,
        prefix_mask=prefix_mask,
    )

    expert_width = m.action_in_proj.out_features
    time_emb_sin = create_sinusoidal_pos_embedding(
        model_time, expert_width, min_period=cfg.min_period, max_period=cfg.max_period, device=torch.device("cpu")
    ).float()
    if time_emb_sin.ndim == 2:
        time_emb_sin_np = time_emb_sin.numpy()[:, None, None, :]
    else:
        time_emb_sin_np = time_emb_sin.numpy()[:, None, :, :]

    original_action_dim = cfg.output_features[ACTION].shape[0]
    loss_mask_np = np.zeros((bsize, 1, seq_s, cfg.max_action_dim), dtype=np.float32)
    loss_mask_np[:, :, :, :original_action_dim] = 1.0
    step_ignore = action_is_pad_np.copy()
    if prefix_mask is not None:
        step_ignore |= prefix_mask.numpy()
    loss_mask_np *= (~step_ignore).astype(np.float32)[:, None, :, None]

    pos_prefix = pos_ids[:, :seq_p]
    pos_exp = pos_ids[:, seq_p:]
    mask_prefix_bool = att_2d[:, :seq_p, :seq_p]
    mask_action_bool = att_2d[:, seq_p:, :]

    def _upload(arr: np.ndarray) -> ttml.autograd.Tensor:
        t = ttml.autograd.Tensor.from_numpy(
            np.array(arr, dtype=np.float32, copy=True, order="C"),
            ttnn.Layout.TILE,
            ttnn.DataType.BFLOAT16,
            dp_mapper,
        )
        t.set_requires_grad(False)
        return t

    head_dim = int(m.paligemma_with_expert.paligemma.model.language_model.config.head_dim)
    cos_prefix, sin_prefix = build_hf_rope_cos_sin(pos_prefix, head_dim, 10_000.0, mapper=dp_mapper)
    cos_exp, sin_exp = build_hf_rope_cos_sin(pos_exp, head_dim, 10_000.0, mapper=dp_mapper)

    dp_size = ttml.mesh().axis_size("dp") if (dp_mapper is not None and ttml.maybe_mesh() is not None) else 1
    valid_count_per_shard = float(loss_mask_np.sum()) / float(dp_size)

    return {
        "prefix_embs": _upload(prefix_np[:, None, :, :]),
        "noisy_actions": _upload(x_t.numpy()[:, None, :, :]),
        "target_velocity": _upload(u_t.numpy()[:, None, :, :]),
        "time_emb_sin": _upload(time_emb_sin_np),
        "mask_prefix": make_attention_mask_tensor(mask_prefix_bool, mapper=dp_mapper),
        "mask_action": make_attention_mask_tensor(mask_action_bool, mapper=dp_mapper),
        "cos_prefix": cos_prefix,
        "sin_prefix": sin_prefix,
        "cos_exp": cos_exp,
        "sin_exp": sin_exp,
        "loss_mask": _upload(loss_mask_np),
        "valid_count_per_shard": valid_count_per_shard,
    }


def train_pi05_ttml(cfg: PI05TrainConfig) -> Dict[str, Any]:
    """Run π0.5 (~3.3B) fine-tuning on 1 or 4 Blackhole chips and export native LeRobot checkpoint."""
    if cfg.batch_size % cfg.chips != 0:
        raise ValueError(f"Global batch_size ({cfg.batch_size}) must be divisible by chips ({cfg.chips})")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    ds_meta = LeRobotDatasetMetadata(cfg.dataset_repo_id)
    fps = ds_meta.fps
    chunk_size = 50
    if cfg.policy_path:
        chunk_size = PI05Config.from_pretrained(cfg.policy_path).chunk_size
    delta_timestamps = {ACTION: [i / fps for i in range(chunk_size)]}

    dataset = LeRobotDataset(
        cfg.dataset_repo_id,
        episodes=cfg.episodes,
        delta_timestamps=delta_timestamps,
    )
    pt_policy, preprocessor, postprocessor = _load_upstream_pi05(cfg, ds_meta, dataset)
    print(
        f"[pi05-train] dataset={cfg.dataset_repo_id} frames={len(dataset)} episodes={cfg.episodes or 'all'} "
        f"chips={cfg.chips} global_bs={cfg.batch_size} lora_rank={cfg.lora_rank} "
        f"rtc_delay={cfg.rtc_training_max_delay}"
    )

    ttml.open_device_mesh(ttml.Mesh((1, cfg.chips), ("tp", "dp")))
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
                    f"[pi05 cache_vision] Loaded {len(cached_samples)} cached samples from {cache_path} "
                    f"in {time.perf_counter()-t0:.2f}s"
                )
            else:
                tt_vis_cache = SigLIPVisionTTNN.from_pi05_policy(pt_policy, device=dev) if cfg.use_tt_vision else None
                try:
                    cached_samples = _precompute_pi05_prefix_cache(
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
                    print(f"[pi05 cache_vision] Saved cache to {cache_path}")
        else:
            if cfg.use_tt_vision:
                online_tt_vision = SigLIPVisionTTNN.from_pi05_policy(pt_policy, device=dev)
                pwe = pt_policy.model.paligemma_with_expert
                orig_embed_image = pwe.embed_image
                pwe.embed_image = lambda _img, _tv=online_tt_vision, **kw: _tv(_img).to(dtype=_img.dtype)
            loader = DataLoader(
                dataset,
                batch_size=cfg.batch_size,
                shuffle=True,
                drop_last=True,
                num_workers=cfg.num_workers,
            )

            def _infinite_loader():
                while True:
                    for b in loader:
                        yield b

            loader_iter = _infinite_loader()

        tt_cfg = PI05TTMLConfig.from_pi05_policy(
            pt_policy, train_expert_only=True, include_vlm_layers=True
        )
        tt_model = PI05FlowMatchingTTML(tt_cfg)
        print("[pi05-train] Uploading PaliGemma-2B + Gemma-300M AdaRMS weights to Blackhole...")
        t_up = time.perf_counter()
        tt_model.load_from_pi05_policy(pt_policy)
        print(f"[pi05-train] Weights uploaded in {time.perf_counter()-t_up:.1f}s")

        run_model = tt_model
        if cfg.lora_rank > 0:
            run_model = tt_model.inject_vlm_lora(rank=cfg.lora_rank, alpha=cfg.lora_alpha)
        run_model.train()

        trainable = tt_model.trainable_parameters()
        n_trainable = sum(int(np.prod(t.shape())) for t in trainable.values())
        n_total = sum(int(np.prod(t.shape())) for t in tt_model.parameters().values())
        print(
            f"[pi05-train] TTML params: trainable={n_trainable:,} / total={n_total:,} "
            f"({100.0*n_trainable/n_total:.1f}%)"
        )

        opt_cfg = ttml.optimizers.AdamWConfig.make(
            lr=cfg.lr,
            beta1=0.9,
            beta2=0.999,
            epsilon=1e-8,
            weight_decay=cfg.weight_decay,
            stochastic_rounding=True,
        )
        opt = ttml.optimizers.AdamW(trainable, opt_cfg)

        loss_history: List[float] = []
        device_step_times: List[float] = []
        wall_step_times: List[float] = []

        t_train_start = time.perf_counter()
        for step in range(cfg.steps):
            t_wall0 = time.perf_counter()
            cur_lr = _cosine_lr(step, cfg.steps, cfg.lr, cfg.min_lr, cfg.warmup_steps)
            opt.set_lr(cur_lr)

            if cached_samples is not None:
                b_idx = rng.integers(0, len(cached_samples), size=cfg.batch_size)
                inputs = _build_pi05_inputs_from_cache(cached_samples, b_idx, pt_policy, rng, dp_mapper=dp_mapper)
            else:
                raw_batch = next(loader_iter)
                proc_batch = preprocessor(raw_batch)
                inputs = extract_pi05_inputs(pt_policy, proc_batch, dp_mapper=dp_mapper)

            t_dev0 = time.perf_counter()
            opt.zero_grad()
            v_pred = run_model(
                noisy_actions=inputs["noisy_actions"],
                time_emb_sin=inputs["time_emb_sin"],
                mask_action=inputs["mask_action"],
                cos_exp=inputs["cos_exp"],
                sin_exp=inputs["sin_exp"],
                prefix_embs=inputs["prefix_embs"],
                mask_prefix=inputs["mask_prefix"],
                cos_prefix=inputs["cos_prefix"],
                sin_prefix=inputs["sin_prefix"],
            )
            loss = masked_mse_loss(
                v_pred,
                inputs["target_velocity"],
                inputs["loss_mask"],
                valid_count=inputs["valid_count_per_shard"],
            )
            loss.backward(False)
            if cfg.chips > 1:
                ttml.sync_gradients(trainable)
            if cfg.grad_clip_norm > 0:
                ttml.core.clip_grad_norm(trainable, cfg.grad_clip_norm)
            opt.step()
            ttml.autograd.AutoContext.get_instance().reset_graph()

            if loss_composer is not None:
                loss_val = float(np.mean(loss.to_numpy(ttnn.DataType.FLOAT32, composer=loss_composer).reshape(-1)))
            else:
                loss_val = float(loss.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])

            t_now = time.perf_counter()
            dev_dt = t_now - t_dev0
            wall_dt = t_now - t_wall0
            loss_history.append(loss_val)
            device_step_times.append(dev_dt)
            wall_step_times.append(wall_dt)

            if step == 0 or (step + 1) % cfg.log_interval == 0 or step == cfg.steps - 1:
                print(
                    f"[step {step+1:4d}/{cfg.steps}] loss={loss_val:.5f} lr={cur_lr:.2e} "
                    f"dev={dev_dt*1000:.1f}ms wall={wall_dt*1000:.1f}ms "
                    f"({cfg.batch_size / wall_dt:.1f} samples/s)"
                )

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
            print(f"[pi05-train] 4-chip parameter replication max_diff={max_shard_diff:.6f}")

        export_dir = Path(cfg.output_dir) / "pretrained_model"
        if cfg.save_checkpoint:
            export_dir.mkdir(parents=True, exist_ok=True)
            tt_model.export_to_pi05_policy(pt_policy)
            pt_policy.save_pretrained(export_dir)
            preprocessor.save_pretrained(export_dir)
            postprocessor.save_pretrained(export_dir)
            print(f"[pi05-train] Saved native LeRobot π0.5 checkpoint to {export_dir}")

        export_verified = False
        if cfg.save_checkpoint and cfg.verify_export:
            reloaded = PI05Policy.from_pretrained(export_dir)
            reloaded.eval()
            sample0 = dataset[0]
            raw0 = torch.utils.data.default_collate([sample0])
            proc0 = preprocessor(raw0)
            with torch.no_grad():
                chunk_pred = reloaded.predict_action_chunk(proc0)
            assert torch.isfinite(chunk_pred).all(), "Reloaded PI05Policy produced non-finite action chunk!"
            export_verified = True
            print(
                f"[pi05-train] Unmodified PI05Policy.from_pretrained verified! "
                f"chunk shape={tuple(chunk_pred.shape)} step0={chunk_pred[0, 0].numpy().round(3).tolist()}"
            )

        steady_dev_ms = 1000.0 * float(np.median(device_step_times[min(3, len(device_step_times) - 1) :]))
        steady_wall_ms = 1000.0 * float(np.median(wall_step_times[min(3, len(wall_step_times) - 1) :]))
        summary = {
            "config": asdict(cfg),
            "initial_loss": float(np.mean(loss_history[: min(5, len(loss_history))])),
            "final_loss": float(np.mean(loss_history[-min(5, len(loss_history)) :])),
            "steady_device_step_ms": steady_dev_ms,
            "steady_wall_step_ms": steady_wall_ms,
            "steady_samples_per_sec_device": cfg.batch_size / (steady_dev_ms / 1000.0),
            "steady_samples_per_sec_wall": cfg.batch_size / (steady_wall_ms / 1000.0),
            "total_wall_s": total_wall,
            "max_shard_diff": max_shard_diff,
            "export_verified": export_verified,
        }
        out_root = Path(cfg.output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "train_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[pi05-train] Summary: {json.dumps(summary, indent=2)}")
        return summary
    finally:
        if orig_embed_image is not None:
            pt_policy.model.paligemma_with_expert.embed_image = orig_embed_image
        if online_tt_vision is not None:
            online_tt_vision.deallocate()
        ttml.close_device_mesh()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train π0.5 (~3.3B) on Tenstorrent Blackhole via tt-train (ttml)")
    parser.add_argument("--dataset.repo_id", dest="dataset_repo_id", default="lerobot/svla_so101_pickplace")
    parser.add_argument("--policy.path", dest="policy_path", default="lerobot/pi05_base")
    parser.add_argument("--episodes", type=str, default=None)
    parser.add_argument("--output_dir", default="outputs/pi05_ttml")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--min_lr", type=float, default=2.5e-6)
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--weight_decay", type=float, default=1e-10)
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    parser.add_argument("--lora_rank", type=int, default=0)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--rtc_training_max_delay", type=int, default=0)
    parser.add_argument("--knowledge_insulation", action="store_true")
    parser.add_argument("--chips", type=int, choices=[1, 4], default=1)
    parser.add_argument("--cache_vision", action="store_true")
    parser.add_argument("--cache_file", type=str, default=None)
    parser.add_argument("--max_cached_samples", type=int, default=128)
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rename_map", type=str, default=None)
    parser.add_argument("--empty_cameras", type=int, default=0)
    parser.add_argument("--no_tt_vision", action="store_true", help="Disable Blackhole ttnn SigLIP (use CPU SigLIP)")
    parser.add_argument("--no_save", action="store_true")
    parser.add_argument("--no_verify_export", action="store_true")
    args = parser.parse_args()

    episodes = [int(x.strip()) for x in args.episodes.split(",") if x.strip()] if args.episodes else None
    policy_path = None if args.policy_path.lower() in ("none", "") else args.policy_path
    rename_map = json.loads(args.rename_map) if args.rename_map else None

    cfg = PI05TrainConfig(
        dataset_repo_id=args.dataset_repo_id,
        policy_path=policy_path,
        episodes=episodes,
        output_dir=args.output_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        rtc_training_max_delay=args.rtc_training_max_delay,
        knowledge_insulation=args.knowledge_insulation,
        chips=args.chips,
        cache_vision=args.cache_vision,
        cache_file=args.cache_file,
        max_cached_samples=args.max_cached_samples,
        log_interval=args.log_interval,
        seed=args.seed,
        rename_map=rename_map,
        empty_cameras=args.empty_cameras,
        use_tt_vision=not args.no_tt_vision,
        save_checkpoint=not args.no_save,
        verify_export=not args.no_verify_export,
    )
    train_pi05_ttml(cfg)


if __name__ == "__main__":
    main()
