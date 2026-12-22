"""End-to-end ``DiffusionPolicy`` training on Tenstorrent Blackhole via tt-train (ttml).

Supports:
  - Unmodified upstream ``LeRobotDataset`` v3 & ``StreamingLeRobotDataset`` (``--streaming``)
  - 1-chip (``--chips 1``) and 4-chip QuietBox 2 DDP (``--chips 4``, ``bh_1_4_line_ring.textproto``)
  - Hybrid trainable ``DiffusionRgbEncoder`` (``--train_encoder``, ResNet18 + SpatialSoftmax)
    with ``--preload_images`` for high-throughput training, or frozen RGB encoder
  - RABC (``--rabc_score_name``), ``--grad_accum_steps``, ``--save_freq``, exact AdamW
    ``--resume_from``, and JSONL / Trackio / WandB logging
  - Native LeRobot ``DiffusionPolicy`` checkpoint export loadable directly by ``tt-lerobot-eval``,
    ``lerobot-eval``, and ``lerobot-rollout``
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
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.processor import rename_stats
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE
from lerobot.utils.feature_utils import dataset_to_policy_features

from tt_lerobot.models.diffusion_ttml import (
    DiffusionTTMLConfig,
    DiffusionUnet1dTTML,
    backward_diffusion_encoder,
    extract_diffusion_inputs,
)
from tt_lerobot.ops.losses import masked_mse_loss
from tt_lerobot.train.train_utils import (
    MetricsLogger,
    build_rabc_weighter,
    load_training_state,
    save_training_state,
)


@dataclass
class DiffusionTrainConfig:
    dataset_repo_id: str = "lerobot/pusht"
    dataset_root: Optional[str] = None
    policy_path: Optional[str] = None
    episodes: Optional[List[int]] = None
    output_dir: str = "outputs/diffusion_ttml"
    steps: int = 2000
    batch_size: int = 32
    grad_accum_steps: int = 1
    lr: float = 1e-4
    min_lr: float = 1e-5
    warmup_steps: int = 100
    weight_decay: float = 1e-6
    grad_clip_norm: float = 10.0
    # Architecture
    n_obs_steps: int = 2
    horizon: int = 16
    n_action_steps: int = 8
    down_dims: Tuple[int, ...] = (256, 512, 1024)
    kernel_size: int = 5
    n_groups: int = 8
    diffusion_step_embed_dim: int = 128
    noise_scheduler_type: str = "DDPM"
    num_train_timesteps: int = 100
    num_inference_steps: Optional[int] = 100
    train_encoder: bool = True
    lr_encoder: float = 1e-4
    # Hardware & data
    chips: int = 1
    preload_images: bool = False
    max_cached_samples: int = 0
    num_workers: int = 4
    log_interval: int = 100
    seed: int = 42
    rename_map: Optional[Dict[str, str]] = None
    streaming: bool = False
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
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _load_upstream_diffusion(
    train_cfg: DiffusionTrainConfig,
    ds_meta: LeRobotDatasetMetadata,
) -> Tuple[DiffusionPolicy, Any, Any]:
    rename_map = train_cfg.rename_map or {}
    if train_cfg.policy_path:
        policy_cfg = DiffusionConfig.from_pretrained(train_cfg.policy_path)
        policy_cfg.device = "cpu"
        policy_cfg.pretrained_path = train_cfg.policy_path
    else:
        policy_cfg = DiffusionConfig(
            n_obs_steps=train_cfg.n_obs_steps,
            horizon=train_cfg.horizon,
            n_action_steps=train_cfg.n_action_steps,
            down_dims=train_cfg.down_dims,
            kernel_size=train_cfg.kernel_size,
            n_groups=train_cfg.n_groups,
            diffusion_step_embed_dim=train_cfg.diffusion_step_embed_dim,
            noise_scheduler_type=train_cfg.noise_scheduler_type,
            num_train_timesteps=train_cfg.num_train_timesteps,
            num_inference_steps=train_cfg.num_inference_steps,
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


def _preload_diffusion_dataset(
    pt_policy: DiffusionPolicy,
    preprocessor: Any,
    dataset: LeRobotDataset,
    max_samples: int,
    seed: int,
    num_workers: int = 4,
) -> Dict[str, Any]:
    cfg = pt_policy.config
    total = len(dataset)
    n = min(total, max_samples) if max_samples > 0 else total
    if n < total:
        rng = np.random.default_rng(seed)
        ds_iter = torch.utils.data.Subset(dataset, rng.choice(total, size=n, replace=False).tolist())
    else:
        ds_iter = dataset

    print(f"[diff preload] Preloading {n} normalized samples (of {total}) into host RAM...")
    t0 = time.perf_counter()
    loader = DataLoader(ds_iter, batch_size=128, shuffle=False, num_workers=num_workers, drop_last=False)
    img_lists: Dict[str, List[np.ndarray]] = {k: [] for k in (cfg.image_features or {})}
    all_states, all_envs, all_actions, all_pads, all_indices = [], [], [], [], []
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
                all_envs.append(batch[OBS_ENV_STATE].float().cpu().numpy().astype(np.float32))
            all_actions.append(batch[ACTION].float().cpu().numpy().astype(np.float32))
            pad_t = batch.get("action_is_pad")
            all_pads.append(pad_t.bool().cpu().numpy() if pad_t is not None else np.zeros((bsize, cfg.horizon), dtype=bool))
            all_indices.append(g_idx.cpu().numpy().astype(np.int64) if g_idx is not None else np.arange(bsize, dtype=np.int64))
    out: Dict[str, Any] = {
        "images": {k: np.concatenate(v, axis=0) for k, v in img_lists.items()},
        "actions": np.concatenate(all_actions, axis=0),
        "action_is_pad": np.concatenate(all_pads, axis=0),
        "index": np.concatenate(all_indices, axis=0),
    }
    if all_states:
        out["state"] = np.concatenate(all_states, axis=0)
    if all_envs:
        out["env_state"] = np.concatenate(all_envs, axis=0)
    elapsed = time.perf_counter() - t0
    print(f"[diff preload] Preloaded {len(out['actions'])} samples in {elapsed:.1f}s")
    return out


def _export_diffusion_checkpoint(
    export_dir: Path,
    tt_model: DiffusionUnet1dTTML,
    pt_policy: DiffusionPolicy,
    preprocessor: Any,
    postprocessor: Any,
) -> None:
    export_dir.mkdir(parents=True, exist_ok=True)
    tt_model.export_to_diffusion_policy(pt_policy)
    pt_policy.save_pretrained(export_dir)
    preprocessor.save_pretrained(export_dir)
    postprocessor.save_pretrained(export_dir)


def train_diffusion_ttml(cfg: DiffusionTrainConfig) -> Dict[str, Any]:
    """Train ``DiffusionPolicy`` on 1 or 4 Blackhole chips and export native LeRobot checkpoint."""
    if cfg.batch_size % cfg.chips != 0:
        raise ValueError(f"Global batch_size ({cfg.batch_size}) must be divisible by chips ({cfg.chips})")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    ds_meta = LeRobotDatasetMetadata(cfg.dataset_repo_id, root=cfg.dataset_root)
    pt_policy, preprocessor, postprocessor = _load_upstream_diffusion(cfg, ds_meta)
    fps = ds_meta.fps
    pcfg = pt_policy.config
    inv_rename = {v: k for k, v in (cfg.rename_map or {}).items()}

    delta_timestamps: Dict[str, List[float]] = {
        ACTION: [i / fps for i in pcfg.action_delta_indices],
    }
    for feat_key in pcfg.input_features:
        src_key = inv_rename.get(feat_key, feat_key)
        delta_timestamps[src_key] = [i / fps for i in pcfg.observation_delta_indices]

    if cfg.streaming:
        from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset

        dataset: Any = StreamingLeRobotDataset(
            cfg.dataset_repo_id,
            root=cfg.dataset_root,
            episodes=cfg.episodes,
            delta_timestamps=delta_timestamps,
            seed=cfg.seed,
            repeat=True,
        )
        n_frames_str = "streaming"
    else:
        dataset = LeRobotDataset(
            cfg.dataset_repo_id,
            root=cfg.dataset_root,
            episodes=cfg.episodes,
            delta_timestamps=delta_timestamps,
        )
        n_frames_str = str(len(dataset))

    eff_bs = cfg.batch_size * cfg.grad_accum_steps
    print(
        f"[diff-train] dataset={cfg.dataset_repo_id} frames={n_frames_str} chips={cfg.chips} "
        f"eff_bs={eff_bs} horizon={pcfg.horizon} n_obs={pcfg.n_obs_steps} down_dims={pcfg.down_dims}"
    )

    rabc_weighter = None
    if cfg.rabc_score_name and not cfg.streaming:
        rabc_weighter = build_rabc_weighter(
            dataset,
            cfg.rabc_score_name,
            signal_name=cfg.rabc_signal,
            chunk_size=pcfg.horizon,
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

    preloaded_data = None
    if cfg.preload_images and not cfg.streaming:
        preloaded_data = _preload_diffusion_dataset(
            pt_policy, preprocessor, dataset, cfg.max_cached_samples, cfg.seed, num_workers=cfg.num_workers
        )

    ttml.open_device_mesh(ttml.Mesh((1, cfg.chips), ("tp", "dp")))
    try:
        mesh = ttml.mesh()
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        dp_mapper = mesh.axis_mapper("dp", tdim=0) if cfg.chips > 1 else None
        loss_composer = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0) if cfg.chips > 1 else None
        grad_composer = ttnn.ConcatMeshToTensor(dev, dim=0) if cfg.chips > 1 else None

        loader_iter = None
        if preloaded_data is None:
            loader = DataLoader(
                dataset,
                batch_size=cfg.batch_size,
                shuffle=not cfg.streaming,
                drop_last=True,
                num_workers=0,
            )

            def _inf():
                while True:
                    for b in loader:
                        yield b

            loader_iter = _inf()

        tt_cfg = DiffusionTTMLConfig.from_diffusion_policy(pt_policy)
        tt_model = DiffusionUnet1dTTML(tt_cfg)
        tt_model.load_from_diffusion_policy(pt_policy)
        tt_model.train()

        enc_opt = None
        enc_params: List[torch.nn.Parameter] = []
        if cfg.train_encoder and hasattr(pt_policy.diffusion, "rgb_encoder"):
            pt_policy.diffusion.rgb_encoder.train()
            enc_params = [p for p in pt_policy.diffusion.rgb_encoder.parameters() if p.requires_grad]
            enc_opt = torch.optim.AdamW(enc_params, lr=cfg.lr_encoder, weight_decay=cfg.weight_decay)

        trainable = tt_model.trainable_parameters()
        n_trainable = sum(int(np.prod(t.shape())) for t in trainable.values())
        print(f"[diff-train] Blackhole U-Net trainable params: {n_trainable:,}")

        opt_cfg = ttml.optimizers.AdamWConfig.make(
            lr=cfg.lr,
            beta1=0.95,
            beta2=0.999,
            epsilon=1e-8,
            weight_decay=cfg.weight_decay,
            stochastic_rounding=True,
        )
        opt = ttml.optimizers.AdamW(trainable, opt_cfg)

        start_step = 0
        if cfg.resume_from:
            start_step = load_training_state(cfg.resume_from, trainable_params=trainable, optimizer=opt, rng=rng)
            enc_st_path = Path(cfg.resume_from) / "rgb_encoder_state.pt"
            if enc_opt is not None and enc_st_path.is_file():
                st = torch.load(enc_st_path, weights_only=False)
                pt_policy.diffusion.rgb_encoder.load_state_dict(st["encoder"])
                enc_opt.load_state_dict(st["optimizer"])

        loss_history: List[float] = []
        device_step_times: List[float] = []
        wall_step_times: List[float] = []
        t_train_start = time.perf_counter()

        for step in range(start_step, cfg.steps):
            t_wall0 = time.perf_counter()
            cur_lr = _cosine_lr(step, cfg.steps, cfg.lr, cfg.min_lr, cfg.warmup_steps)
            opt.set_lr(cur_lr)
            if enc_opt is not None:
                enc_min = cfg.lr_encoder * (cfg.min_lr / max(cfg.lr, 1e-12))
                cur_enc_lr = _cosine_lr(step, cfg.steps, cfg.lr_encoder, enc_min, cfg.warmup_steps)
                for pg in enc_opt.param_groups:
                    pg["lr"] = cur_enc_lr
                enc_opt.zero_grad(set_to_none=True)

            opt.zero_grad()
            step_loss_sum = 0.0
            dev_dt_accum = 0.0

            for _micro in range(cfg.grad_accum_steps):
                sample_weights_np = None
                if preloaded_data is not None:
                    b_idx = rng.integers(0, len(preloaded_data["actions"]), size=cfg.batch_size)
                    if rabc_weighter is not None:
                        w_t, _ = rabc_weighter.compute_batch_weights({"index": torch.from_numpy(preloaded_data["index"][b_idx].copy())})
                        sample_weights_np = w_t.cpu().numpy()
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
                else:
                    raw_batch = next(loader_iter)
                    if rabc_weighter is not None:
                        w_t, _ = rabc_weighter.compute_batch_weights(raw_batch)
                        sample_weights_np = w_t.cpu().numpy()
                    proc_batch = preprocessor(raw_batch)

                inputs = extract_diffusion_inputs(
                    pt_policy,
                    proc_batch,
                    dp_mapper=dp_mapper,
                    sample_weights=sample_weights_np,
                    train_encoder=(enc_opt is not None),
                )

                t_dev0 = time.perf_counter()
                pred = tt_model(inputs["noisy_actions"], inputs["timestep_sin_emb"], inputs["global_cond"])
                loss = masked_mse_loss(pred, inputs["target"], inputs["loss_mask"], valid_count=inputs["valid_count_per_shard"])
                loss_for_bwd = (
                    loss if cfg.grad_accum_steps == 1 else ttml.ops.binary.mul(loss, 1.0 / float(cfg.grad_accum_steps))
                )
                loss_for_bwd.backward(False)
                if enc_opt is not None:
                    backward_diffusion_encoder(
                        inputs["global_cond"], inputs["global_cond_pt"], chips=cfg.chips, grad_composer=grad_composer
                    )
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
            if enc_opt is not None:
                if cfg.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(enc_params, cfg.grad_clip_norm)
                enc_opt.step()
            dev_dt = dev_dt_accum + (time.perf_counter() - t_opt0)
            wall_dt = time.perf_counter() - t_wall0

            loss_val = step_loss_sum / float(cfg.grad_accum_steps)
            loss_history.append(loss_val)
            device_step_times.append(dev_dt)
            wall_step_times.append(wall_dt)

            metrics_logger.log(
                step + 1,
                {
                    "loss": loss_val,
                    "lr": cur_lr,
                    "dev_ms": dev_dt * 1000.0,
                    "wall_ms": wall_dt * 1000.0,
                    "samples_per_sec_dev": eff_bs / max(dev_dt, 1e-9),
                    "samples_per_sec_wall": eff_bs / max(wall_dt, 1e-9),
                },
            )
            if step == start_step or (step + 1) % cfg.log_interval == 0 or step == cfg.steps - 1:
                print(
                    f"[step {step+1:5d}/{cfg.steps}] loss={loss_val:.5f} lr={cur_lr:.2e} "
                    f"dev={dev_dt*1000:.1f}ms wall={wall_dt*1000:.1f}ms ({eff_bs / wall_dt:.1f} samples/s)"
                )

            if cfg.save_freq > 0 and (step + 1) % cfg.save_freq == 0 and (step + 1) < cfg.steps:
                ckpt_dir = out_root / f"checkpoint_step_{step + 1:06d}"
                save_training_state(ckpt_dir, step=step + 1, trainable_params=trainable, optimizer=opt, chips=cfg.chips, rng=rng)
                if enc_opt is not None:
                    torch.save({"encoder": pt_policy.diffusion.rgb_encoder.state_dict(), "optimizer": enc_opt.state_dict()}, ckpt_dir / "rgb_encoder_state.pt")
                if cfg.save_checkpoint:
                    _export_diffusion_checkpoint(ckpt_dir / "pretrained_model", tt_model, pt_policy, preprocessor, postprocessor)

        total_wall = time.perf_counter() - t_train_start

        max_shard_diff = 0.0
        if cfg.chips > 1:
            param_composer = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0)
            for name, p in list(trainable.items())[:8]:
                shards = p.to_numpy(ttnn.DataType.FLOAT32, composer=param_composer)
                chunk = shards.shape[0] // cfg.chips
                ref = shards[:chunk]
                for c in range(1, cfg.chips):
                    max_shard_diff = max(max_shard_diff, float(np.max(np.abs(ref - shards[c * chunk : (c + 1) * chunk]))))
            print(f"[diff-train] 4-chip parameter replication max_diff={max_shard_diff:.6f}")

        export_dir = out_root / "pretrained_model"
        if cfg.save_checkpoint:
            _export_diffusion_checkpoint(export_dir, tt_model, pt_policy, preprocessor, postprocessor)
            save_training_state(out_root, step=cfg.steps, trainable_params=trainable, optimizer=opt, chips=cfg.chips, rng=rng)
            if enc_opt is not None:
                torch.save({"encoder": pt_policy.diffusion.rgb_encoder.state_dict(), "optimizer": enc_opt.state_dict()}, out_root / "rgb_encoder_state.pt")
            print(f"[diff-train] Saved native LeRobot DiffusionPolicy checkpoint to {export_dir}")

        export_verified = False
        if cfg.save_checkpoint and cfg.verify_export and not cfg.streaming:
            reloaded = DiffusionPolicy.from_pretrained(export_dir)
            reloaded.eval()
            raw0 = torch.utils.data.default_collate([dataset[0]])
            proc0 = preprocessor(raw0)
            with torch.no_grad():
                chunk0 = reloaded.predict_action_chunk(proc0)
            assert torch.isfinite(chunk0).all()
            export_verified = True
            print(f"[diff-train] Unmodified DiffusionPolicy.from_pretrained verified! chunk={tuple(chunk0.shape)}")

        steady_slice = min(5, max(0, len(device_step_times) - 1))
        steady_dev_ms = 1000.0 * float(np.median(device_step_times[steady_slice:])) if device_step_times else 0.0
        steady_wall_ms = 1000.0 * float(np.median(wall_step_times[steady_slice:])) if wall_step_times else 0.0
        summary = {
            "config": asdict(cfg),
            "start_step": start_step,
            "completed_steps": cfg.steps,
            "initial_loss": float(np.mean(loss_history[: min(5, len(loss_history))])) if loss_history else None,
            "final_loss": float(np.mean(loss_history[-min(5, len(loss_history)) :])) if loss_history else None,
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
        print(f"[diff-train] Summary: {json.dumps(summary, indent=2)}")
        return summary
    finally:
        metrics_logger.close()
        ttml.close_device_mesh()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LeRobot DiffusionPolicy on Tenstorrent Blackhole via ttml")
    parser.add_argument("--dataset.repo_id", dest="dataset_repo_id", default="lerobot/pusht")
    parser.add_argument("--dataset.root", dest="dataset_root", default=None)
    parser.add_argument("--policy.path", dest="policy_path", default=None)
    parser.add_argument("--episodes", type=str, default=None)
    parser.add_argument("--output_dir", default="outputs/diffusion_ttml")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--grad_clip_norm", type=float, default=10.0)
    parser.add_argument("--n_obs_steps", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--n_action_steps", type=int, default=8)
    parser.add_argument("--down_dims", type=str, default="256,512,1024")
    parser.add_argument("--kernel_size", type=int, default=5)
    parser.add_argument("--n_groups", type=int, default=8)
    parser.add_argument("--noise_scheduler_type", choices=["DDPM", "DDIM"], default="DDPM")
    parser.add_argument("--num_train_timesteps", type=int, default=100)
    parser.add_argument("--num_inference_steps", type=int, default=100)
    parser.add_argument("--freeze_encoder", action="store_true")
    parser.add_argument("--lr_encoder", type=float, default=1e-4)
    parser.add_argument("--chips", type=int, choices=[1, 4], default=1)
    parser.add_argument("--preload_images", action="store_true")
    parser.add_argument("--max_cached_samples", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rename_map", type=str, default=None)
    parser.add_argument("--streaming", action="store_true")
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
    down_dims = tuple(int(x.strip()) for x in args.down_dims.split(",") if x.strip())
    rename_map = json.loads(args.rename_map) if args.rename_map else None

    cfg = DiffusionTrainConfig(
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
        n_obs_steps=args.n_obs_steps,
        horizon=args.horizon,
        n_action_steps=args.n_action_steps,
        down_dims=down_dims,
        kernel_size=args.kernel_size,
        n_groups=args.n_groups,
        noise_scheduler_type=args.noise_scheduler_type,
        num_train_timesteps=args.num_train_timesteps,
        num_inference_steps=args.num_inference_steps,
        train_encoder=not args.freeze_encoder,
        lr_encoder=args.lr_encoder,
        chips=args.chips,
        preload_images=args.preload_images,
        max_cached_samples=args.max_cached_samples,
        num_workers=args.num_workers,
        log_interval=args.log_interval,
        seed=args.seed,
        rename_map=rename_map,
        streaming=args.streaming,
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
    train_diffusion_ttml(cfg)


if __name__ == "__main__":
    main()
