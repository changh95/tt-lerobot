"""Shared production training utilities for Blackhole ``ttml`` trainers.

Provides:
  - RABC sample weighting (wrapping unmodified upstream ``lerobot.rewards.RABCWeights``
    consuming native ``scores/<name>.parquet`` produced by ``tt-lerobot-score``)
  - Resumable checkpointing (``save_training_state`` / ``load_training_state``) saving and
    restoring model parameters, ``ttml.optimizers.AdamW`` moments & step counter, and RNGs
    for both 1-chip and 4-chip replicated DDP meshes
  - Structured JSONL + optional Trackio / Weights & Biases metrics logging
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from safetensors.numpy import load_file as st_load_numpy
from safetensors.numpy import save_file as st_save_numpy

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. RABC (Reward-Aligned Behavior Cloning) sample weighting
# ---------------------------------------------------------------------------


def build_rabc_weighter(
    dataset: Any,
    score_name: str,
    *,
    signal_name: Optional[str] = None,
    chunk_size: int = 50,
    kappa: float = 0.01,
) -> Any:
    """Create an upstream ``lerobot.rewards.RABCWeights`` over native dataset scores."""
    from lerobot.rewards import RABCWeights, load_signal_descriptors

    descriptors = load_signal_descriptors(dataset, score_name)
    resolved_signal = signal_name
    if resolved_signal is None:
        if "progress" in descriptors and descriptors["progress"].greater_is_better is True:
            resolved_signal = "progress"
        else:
            progress_cands = [
                k for k, d in descriptors.items() if d.greater_is_better is True and k.endswith(".progress")
            ]
            if progress_cands:
                resolved_signal = sorted(progress_cands)[0]
            else:
                candidates = [k for k, d in descriptors.items() if d.greater_is_better is True]
                if not candidates:
                    raise ValueError(
                        f"Score '{score_name}' has no signal with greater_is_better=True "
                        f"(found: {sorted(descriptors)})"
                    )
                resolved_signal = sorted(candidates)[0]

    weighter = RABCWeights(
        dataset=dataset,
        score_name=score_name,
        signal_name=resolved_signal,
        chunk_size=chunk_size,
        kappa=kappa,
        device=torch.device("cpu"),
    )
    stats = weighter.get_stats()
    print(
        f"[rabc] Loaded score='{score_name}' signal='{resolved_signal}' "
        f"frames={stats['num_frames']} delta_mean={stats['delta_mean']:.4f} "
        f"delta_std={stats['delta_std']:.4f} mean_weight={stats['dataset_mean_weight']:.4f}"
    )
    return weighter


def apply_sample_weights_to_loss_mask(
    loss_mask_np: np.ndarray,
    sample_weights_np: Optional[np.ndarray],
    dp_size: int = 1,
) -> Tuple[np.ndarray, float]:
    """Fold per-sample RABC weights into ``loss_mask_np`` matching upstream ``(per_sample_loss * w).mean()``.

    Args:
        loss_mask_np: ``[B, 1, T, D]`` float32 mask (1.0 on valid positions, 0.0 on padded/clean).
        sample_weights_np: Optional ``[B]`` float32 weights from ``RABCWeights.compute_batch_weights``.
        dp_size: Number of DDP shards along batch dim 0.

    Returns:
        ``(weighted_mask_np, valid_count_per_shard)`` suitable for ``masked_mse_loss`` / ``masked_l1_loss``.
    """
    if sample_weights_np is None:
        return loss_mask_np, float(loss_mask_np.sum()) / float(dp_size)

    w = np.asarray(sample_weights_np, dtype=np.float32).reshape(-1)
    bsize = int(loss_mask_np.shape[0])
    if w.shape[0] != bsize:
        raise ValueError(f"sample_weights length {w.shape[0]} != batch size {bsize}")

    per_sample_valid = np.maximum(loss_mask_np.sum(axis=(1, 2, 3)), 1.0)
    mean_valid = float(np.mean(per_sample_valid))
    scale = (w * (mean_valid / per_sample_valid)).astype(np.float32)[:, None, None, None]
    weighted_mask = (loss_mask_np * scale).astype(np.float32)
    valid_count_per_shard = (float(bsize) * mean_valid) / float(dp_size)
    return weighted_mask, valid_count_per_shard


# ---------------------------------------------------------------------------
# 2. Resumable TTML checkpointing (weights + AdamW moments + steps + RNGs)
# ---------------------------------------------------------------------------


def _get_tensor_placements(tensor: Any) -> list[Any]:
    """Return per-mesh-axis placements of a ``ttml.autograd.Tensor``."""
    try:
        from ttml.fsdp import _get_placements

        return list(_get_placements(tensor))
    except Exception:
        return []


def _read_replicated_param(tensor: Any, chips: int, composer: Any = None) -> np.ndarray:
    """Read canonical full float32 array from a 1-chip, DDP-replicated, or FSDP-sharded ``ttml`` tensor."""
    import ttml
    import ttnn

    if chips <= 1:
        return np.array(tensor.to_numpy(ttnn.DataType.FLOAT32), dtype=np.float32, copy=True, order="C")

    placements = _get_tensor_placements(tensor)
    shard_dims = [p.dim for p in placements if isinstance(p, ttnn.PlacementShard)]
    if shard_dims:
        # FSDP-sharded along dim `d` on a 1xN mesh: concat shards along `d` to recover canonical full shape
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        d = int(shard_dims[0])
        fsdp_composer = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, d)
        full = tensor.to_numpy(ttnn.DataType.FLOAT32, composer=fsdp_composer)
        return np.array(full, dtype=np.float32, copy=True, order="C")

    if composer is not None:
        full = tensor.to_numpy(ttnn.DataType.FLOAT32, composer=composer)
        chunk = full.shape[0] // chips
        return np.array(full[:chunk], dtype=np.float32, copy=True, order="C")
    return np.array(tensor.to_numpy(ttnn.DataType.FLOAT32), dtype=np.float32, copy=True, order="C")


def _write_replicated_param(tensor: Any, arr: np.ndarray) -> None:
    """Upload a canonical numpy array to a 1-chip, DDP-replicated, or FSDP-sharded ``ttml`` tensor."""
    import ttml
    import ttnn

    anon = np.array(arr, dtype=np.float32, copy=True, order="C")
    placements = _get_tensor_placements(tensor)
    has_shard = any(isinstance(p, ttnn.PlacementShard) for p in placements)
    if has_shard:
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        mapper = ttnn.create_mesh_mapper(dev, ttnn.MeshMapperConfig(placements))
        uploaded = ttml.autograd.Tensor.from_numpy(anon, ttnn.Layout.TILE, tensor.dtype(), mapper)
    else:
        uploaded = ttml.autograd.Tensor.from_numpy(anon, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    tensor.set_value(uploaded.get_value())


def save_training_state(
    ckpt_dir: str | Path,
    *,
    step: int,
    trainable_params: Dict[str, Any],
    optimizer: Any,
    chips: int,
    rng: np.random.Generator,
    ema: Any = None,
    lr_scheduler: Any = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save trainable weights, ``ttml`` optimizer states (AdamW/SGD), optional EMA, LR scheduler, and RNG state.

    Supports 1-chip, 4-chip replicated DDP, and 4-chip ``ttml.fsdp`` sharded models seamlessly.
    """
    import ttml

    out = Path(ckpt_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = ttml.autograd.AutoContext.get_instance().get_device()
    composer = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0) if chips > 1 else None

    tensors: Dict[str, np.ndarray] = {}
    for name, p in trainable_params.items():
        tensors[f"param::{name}"] = _read_replicated_param(p, chips, composer)

    opt_sd = optimizer.get_state_dict()
    for state_key, state_val in opt_sd.items():
        if hasattr(state_val, "items"):
            for name, t in state_val.items():
                tensors[f"{state_key}::{name}"] = _read_replicated_param(t, chips, composer)

    if ema is not None:
        for name, arr in ema.state_dict().items():
            tensors[f"ema::{name}"] = np.array(arr, dtype=np.float32, copy=True, order="C")

    st_save_numpy(tensors, str(out / "training_state.safetensors"))

    rng_state = rng.bit_generator.state
    meta: Dict[str, Any] = {
        "step": int(step),
        "optimizer_steps": int(optimizer.get_steps()),
        "chips": int(chips),
        "ema_updates": int(getattr(ema, "num_updates", 0)) if ema is not None else 0,
        "numpy_rng_state": rng_state,
        "torch_rng_state_hex": torch.get_rng_state().numpy().tobytes().hex(),
        "extra": extra_meta or {},
    }
    if lr_scheduler is not None and hasattr(lr_scheduler, "state_dict"):
        sched_sd = {k: v for k, v in lr_scheduler.state_dict().items() if k != "lr_lambdas"}
        meta["lr_scheduler_state"] = sched_sd
    (out / "training_state.json").write_text(json.dumps(meta, indent=2))
    return out


def load_training_state(
    ckpt_dir: str | Path,
    *,
    trainable_params: Dict[str, Any],
    optimizer: Any,
    rng: np.random.Generator,
    ema: Any = None,
    lr_scheduler: Any = None,
) -> int:
    """Restore trainable weights, ``ttml`` optimizer states (AdamW/SGD), optional EMA, LR scheduler, and RNG state.

    Works across 1-chip, 4-chip DDP, and 4-chip FSDP checkpoints.
    Returns the number of completed optimizer steps (``start_step``).
    """
    src = Path(ckpt_dir)
    meta_path = src / "training_state.json"
    st_path = src / "training_state.safetensors"
    if not meta_path.is_file() or not st_path.is_file():
        raise FileNotFoundError(
            f"Resumable training state not found in {src} "
            "(expected training_state.json and training_state.safetensors)"
        )

    meta = json.loads(meta_path.read_text())
    # Copy out of mmap into anonymous RAM (QuietBox 2 Linux 7.0 / KMD 2.9.0 safety)
    raw = st_load_numpy(str(st_path))
    tensors = {k: np.array(v, dtype=np.float32, copy=True, order="C") for k, v in raw.items()}
    del raw

    restored_params = 0
    for name, p in trainable_params.items():
        key = f"param::{name}"
        if key not in tensors:
            raise KeyError(f"Checkpoint {src} missing trainable parameter '{name}'")
        _write_replicated_param(p, tensors[key])
        restored_params += 1

    opt_sd = optimizer.get_state_dict()
    restored_opt = 0
    for state_key, state_val in opt_sd.items():
        if hasattr(state_val, "items"):
            for name, t in state_val.items():
                key = f"{state_key}::{name}"
                if key in tensors:
                    _write_replicated_param(t, tensors[key])
                    restored_opt += 1

    opt_steps = int(meta.get("optimizer_steps", meta["step"]))
    if "steps" in opt_sd:
        opt_sd["steps"] = opt_steps
    optimizer.set_state_dict(opt_sd)
    optimizer.set_steps(opt_steps)

    if ema is not None:
        ema_sd = {k[len("ema::") :]: v for k, v in tensors.items() if k.startswith("ema::")}
        if ema_sd:
            ema.load_state_dict(ema_sd, num_updates=int(meta.get("ema_updates", 0)))

    if lr_scheduler is not None and "lr_scheduler_state" in meta and hasattr(lr_scheduler, "load_state_dict"):
        cur = lr_scheduler.state_dict()
        cur.update(meta["lr_scheduler_state"])
        lr_scheduler.load_state_dict(cur)

    if "numpy_rng_state" in meta:
        rng.bit_generator.state = meta["numpy_rng_state"]
    if "torch_rng_state_hex" in meta:
        raw_bytes = bytes.fromhex(meta["torch_rng_state_hex"])
        torch.set_rng_state(torch.from_numpy(np.frombuffer(raw_bytes, dtype=np.uint8).copy()))

    start_step = int(meta["step"])
    print(
        f"[resume] Restored step={start_step} (opt_steps={opt_steps}, "
        f"params={restored_params}, opt_states={restored_opt}) from {src}"
    )
    return start_step


# ---------------------------------------------------------------------------
# 3. Structured JSONL + optional Trackio / WandB metrics logger
# ---------------------------------------------------------------------------


class MetricsLogger:
    """Lightweight metrics sink writing JSONL plus optional Trackio / WandB backends."""

    def __init__(
        self,
        *,
        jsonl_path: Optional[str | Path] = None,
        trackio_project: Optional[str] = None,
        wandb_project: Optional[str] = None,
        run_name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._jsonl_fh = None
        self._trackio = None
        self._wandb = None

        if jsonl_path is not None:
            p = Path(jsonl_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._jsonl_fh = open(p, "a", encoding="utf-8")

        if trackio_project:
            try:
                import trackio

                trackio.init(project=trackio_project, name=run_name, config=config or {})
                self._trackio = trackio
            except Exception as exc:
                logger.warning("Trackio logging requested but unavailable: %s", exc)

        if wandb_project:
            try:
                import wandb

                wandb.init(project=wandb_project, name=run_name, config=config or {})
                self._wandb = wandb
            except Exception as exc:
                logger.warning("WandB logging requested but unavailable: %s", exc)

    def log(self, step: int, metrics: Dict[str, Any]) -> None:
        record = {"step": int(step), **metrics}
        if self._jsonl_fh is not None:
            self._jsonl_fh.write(json.dumps(record, default=str) + "\n")
            self._jsonl_fh.flush()
        if self._trackio is not None:
            try:
                self._trackio.log(record)
            except Exception:
                pass
        if self._wandb is not None:
            try:
                self._wandb.log(metrics, step=int(step))
            except Exception:
                pass

    def close(self) -> None:
        if self._jsonl_fh is not None:
            try:
                self._jsonl_fh.close()
            finally:
                self._jsonl_fh = None
        if self._trackio is not None:
            try:
                self._trackio.finish()
            except Exception:
                pass
            self._trackio = None
        if self._wandb is not None:
            try:
                self._wandb.finish()
            except Exception:
                pass
            self._wandb = None


# ---------------------------------------------------------------------------
# 4. Unified LeRobotDataset / StreamingLeRobotDataset loader (Track 2C)
# ---------------------------------------------------------------------------


def build_lerobot_dataset(
    repo_id: str,
    *,
    root: Optional[str] = None,
    episodes: Optional[list[int]] = None,
    exclude_episodes: Optional[list[int]] = None,
    delta_timestamps: Optional[Dict[str, list[float]]] = None,
    image_transforms: Any = None,
    streaming: bool = False,
    buffer_size: int = 1000,
    seed: int = 42,
    total_episodes: Optional[int] = None,
) -> Any:
    """Instantiate ``LeRobotDataset`` or ``StreamingLeRobotDataset`` with full upstream options.

    Supports ``episodes``, ``exclude_episodes``, ``image_transforms`` (``ImageTransformsConfig``
    or callable), ``delta_timestamps``, and ``streaming``.
    """
    resolved_episodes = list(episodes) if episodes is not None else None
    if exclude_episodes:
        excl = set(exclude_episodes)
        if resolved_episodes is not None:
            resolved_episodes = [e for e in resolved_episodes if e not in excl]
        elif total_episodes is not None:
            resolved_episodes = [e for e in range(total_episodes) if e not in excl]

    img_tf = image_transforms
    if img_tf is not None and not callable(img_tf):
        from lerobot.transforms import ImageTransforms

        img_tf = ImageTransforms(img_tf) if getattr(img_tf, "enable", False) else None

    if streaming:
        from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset

        return StreamingLeRobotDataset(
            repo_id,
            root=root,
            episodes=resolved_episodes,
            image_transforms=img_tf,
            delta_timestamps=delta_timestamps,
            shuffle=True,
            buffer_size=buffer_size,
            seed=seed,
        )
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset(
        repo_id,
        root=root,
        episodes=resolved_episodes,
        image_transforms=img_tf,
        delta_timestamps=delta_timestamps,
    )


def split_train_eval_episodes(
    total_episodes: int,
    *,
    episodes: Optional[list[int]] = None,
    exclude_episodes: Optional[list[int]] = None,
    eval_split: float = 0.0,
    seed: int = 42,
) -> Tuple[Optional[list[int]], Optional[list[int]]]:
    """Deterministically partition episodes into ``(train_episodes, eval_episodes)`` matching upstream ``eval_split``."""
    all_eps = list(episodes) if episodes is not None else list(range(int(total_episodes)))
    if exclude_episodes:
        excl = set(exclude_episodes)
        all_eps = [e for e in all_eps if e not in excl]

    if eval_split <= 0.0 or len(all_eps) < 2:
        return (all_eps if (episodes is not None or exclude_episodes) else None), None

    if not (0.0 < eval_split < 1.0):
        raise ValueError(f"eval_split must be in [0.0, 1.0), got {eval_split}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(all_eps).tolist()
    n_eval = max(1, int(round(len(perm) * float(eval_split))))
    n_eval = min(n_eval, len(perm) - 1)
    eval_eps = sorted(perm[:n_eval])
    train_eps = sorted(perm[n_eval:])
    return train_eps, eval_eps


def make_infinite_dataloader(
    dataset: Any,
    batch_size: int,
    *,
    streaming: bool = False,
    num_workers: int = 0,
):
    """Create an infinite batch generator compatible with both map-style and streaming IterableDatasets."""
    from torch.utils.data import DataLoader

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=not streaming,
        drop_last=True,
        num_workers=0 if streaming else num_workers,
    )

    def _gen():
        while True:
            for batch in loader:
                yield batch

    return _gen()


# ---------------------------------------------------------------------------
# 5. Exponential Moving Average (EMA) matching upstream lerobot.optim.ema
# ---------------------------------------------------------------------------


class TTParameterEMA:
    """Host-shadow float32 EMA over Blackhole ``ttml`` (and optional host PyTorch) parameters.

    Computes the exact decay schedule of upstream ``lerobot.optim.ema.EMAConfig``
    (``constant``, ``warmup``, or ``power``) with zero extra Blackhole DRAM!
    """

    def __init__(self, ema_cfg: Any = None, *, decay: float = 0.999, update_after_step: int = 0) -> None:
        self.ema_cfg = ema_cfg
        self.decay = float(getattr(ema_cfg, "decay", decay)) if ema_cfg is not None else float(decay)
        self.update_after_step = (
            int(getattr(ema_cfg, "update_after_step", update_after_step))
            if ema_cfg is not None
            else int(update_after_step)
        )
        self.num_updates: int = 0
        self._shadow: Dict[str, np.ndarray] = {}

    def get_decay(self, step: int) -> float:
        """Return EMA decay matching upstream ConstantEMA / WarmupEMA / PowerEMA."""
        if step < self.update_after_step:
            return 0.0
        if self.ema_cfg is None:
            return self.decay
        cfg_type = getattr(self.ema_cfg, "type", "constant")
        n = max(1, self.num_updates + 1)
        if cfg_type == "constant":
            return float(self.ema_cfg.decay)
        if cfg_type == "warmup":
            inv_gamma = float(self.ema_cfg.inv_gamma)
            power = float(self.ema_cfg.power)
            min_d = float(self.ema_cfg.min_decay)
            max_d = float(self.ema_cfg.max_decay)
            d = 1.0 - (1.0 + n / inv_gamma) ** (-power)
            return float(np.clip(d, min_d, max_d))
        if cfg_type == "power":
            # Karras EDM2 power EMA: gamma = sigma_rel -> decay = (1 - 1/n)^(gamma + 1)
            sigma = float(self.ema_cfg.sigma_rel)
            gamma = max(0.0, (1.0 / max(sigma, 1e-6)) ** 2 - 1.0)
            return float((1.0 - 1.0 / float(n + 1)) ** (gamma + 1.0))
        return self.decay

    def update(
        self,
        step: int,
        trainable_params: Dict[str, Any],
        *,
        host_params: Optional[Dict[str, torch.nn.Parameter]] = None,
        chips: int = 1,
        composer: Any = None,
    ) -> float:
        """Blend live parameters into the float32 EMA shadow copy."""
        d = self.get_decay(step)
        first = len(self._shadow) == 0 or step < self.update_after_step
        for name, p in trainable_params.items():
            cur = _read_replicated_param(p, chips, composer)
            if first or name not in self._shadow:
                self._shadow[name] = cur.copy()
            else:
                self._shadow[name] = d * self._shadow[name] + (1.0 - d) * cur
        if host_params:
            for name, hp in host_params.items():
                key = f"host::{name}"
                cur = hp.detach().float().cpu().numpy().copy()
                if first or key not in self._shadow:
                    self._shadow[key] = cur
                else:
                    self._shadow[key] = d * self._shadow[key] + (1.0 - d) * cur
        if step >= self.update_after_step:
            self.num_updates += 1
        return d

    def swap_in(
        self,
        trainable_params: Dict[str, Any],
        *,
        host_params: Optional[Dict[str, torch.nn.Parameter]] = None,
        chips: int = 1,
        composer: Any = None,
    ) -> Dict[str, np.ndarray]:
        """Swap EMA shadow weights onto Blackhole (and host params), returning a backup of live weights."""
        backup: Dict[str, np.ndarray] = {}
        for name, p in trainable_params.items():
            if name in self._shadow:
                backup[name] = _read_replicated_param(p, chips, composer)
                _write_replicated_param(p, self._shadow[name])
        if host_params:
            with torch.no_grad():
                for name, hp in host_params.items():
                    key = f"host::{name}"
                    if key in self._shadow:
                        backup[key] = hp.detach().float().cpu().numpy().copy()
                        hp.copy_(torch.from_numpy(self._shadow[key]).to(device=hp.device, dtype=hp.dtype))
        return backup

    def restore(
        self,
        backup: Dict[str, np.ndarray],
        trainable_params: Dict[str, Any],
        *,
        host_params: Optional[Dict[str, torch.nn.Parameter]] = None,
    ) -> None:
        """Restore live weights backed up by :meth:`swap_in`."""
        for name, p in trainable_params.items():
            if name in backup:
                _write_replicated_param(p, backup[name])
        if host_params:
            with torch.no_grad():
                for name, hp in host_params.items():
                    key = f"host::{name}"
                    if key in backup:
                        hp.copy_(torch.from_numpy(backup[key]).to(device=hp.device, dtype=hp.dtype))

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self._shadow.items()}

    def load_state_dict(self, sd: Dict[str, np.ndarray], *, num_updates: int = 0) -> None:
        self._shadow = {k: np.array(v, dtype=np.float32, copy=True) for k, v in sd.items()}
        self.num_updates = int(num_updates)


# ---------------------------------------------------------------------------
# 6. Hugging Face Hub push & In-Training Closed-Loop Sim Eval
# ---------------------------------------------------------------------------


def push_checkpoint_to_hub(
    export_dir: str | Path,
    repo_id: str,
    *,
    private: Optional[bool] = None,
    tags: Optional[list[str]] = None,
    commit_message: str = "Upload Blackhole-trained LeRobot checkpoint",
) -> str:
    """Push a native LeRobot ``pretrained_model/`` directory to the Hugging Face Hub."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    url = api.upload_folder(
        folder_path=str(export_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
    )
    print(f"[hub] Uploaded {export_dir} -> https://huggingface.co/{repo_id} ({url})")
    return str(url)


def run_inline_sim_eval(
    export_dir: str | Path,
    env_cfg: Any,
    eval_cfg: Any,
    *,
    chips: int = 1,
    seed: int = 1000,
    output_dir: str | Path = "outputs/inline_eval",
    rename_map: Optional[Dict[str, str]] = None,
    task_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Run periodic closed-loop sim evaluation during training without UMD device conflicts.

    - When ``chips == 1``, reuses the already-open Blackhole ``ttml`` mesh (``open_mesh=False``).
    - When ``chips > 1`` (4-chip DDP/FSDP holds all 4 chips), evaluates the exported native
      checkpoint via unmodified ``eval_policy_all`` on CPU so the 4-chip training mesh stays intact.
    """
    import os
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.factory import make_env, make_env_pre_post_processors
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.scripts.lerobot_eval import eval_policy_all

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    env_type = getattr(env_cfg, "type", "pusht")
    if env_type in ("libero", "aloha", "metaworld"):
        os.environ.setdefault("MUJOCO_GL", "egl")

    n_episodes = int(getattr(eval_cfg, "n_episodes", 4) or 4)
    batch_size = int(getattr(eval_cfg, "batch_size", 1) or 1)
    max_steps = getattr(eval_cfg, "max_episode_steps", None)
    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    if chips == 1:
        from tt_lerobot.eval.eval_cli import evaluate_policy_on_blackhole

        return evaluate_policy_on_blackhole(
            policy_path=export_dir,
            env_type=env_type,
            env_task=getattr(env_cfg, "task", None),
            env_task_ids=getattr(env_cfg, "task_ids", None),
            n_episodes=n_episodes,
            batch_size=batch_size,
            max_episode_steps=max_steps,
            max_episodes_rendered=0,
            seed=seed,
            output_dir=out_p,
            rename_map=rename_map,
            task_override=task_override,
            engine="ttml",
            open_mesh=False,
        )

    # 4-chip training holds all 4 ASICs; run unmodified eval_policy_all on CPU against exported weights
    envs = make_env(env_cfg, n_envs=batch_size, use_async_envs=False)
    try:
        policy_cfg = PreTrainedConfig.from_pretrained(str(export_dir))
        policy_cfg.pretrained_path = Path(export_dir)
        policy_cfg.device = "cpu"
        policy = get_policy_class(policy_cfg.type).from_pretrained(str(export_dir), config=policy_cfg)
        policy.to("cpu").eval()
        pre_ov: Dict[str, Any] = {"device_processor": {"device": "cpu"}}
        if rename_map:
            pre_ov["rename_observations_processor"] = {"rename_map": rename_map}
        pre, post = make_pre_post_processors(policy_cfg=policy_cfg, pretrained_path=str(export_dir), preprocessor_overrides=pre_ov)
        env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)
        info = eval_policy_all(
            envs=envs,
            policy=policy,
            env_preprocessor=env_pre,
            env_postprocessor=env_post,
            preprocessor=pre,
            postprocessor=post,
            n_episodes=n_episodes,
            max_episodes_rendered=0,
            videos_dir=None,
            start_seed=seed,
            max_episode_steps=max_steps,
        )
        (out_p / "eval_info.json").write_text(json.dumps(info, indent=2, default=str))
        return info
    finally:
        for suite in envs.values():
            for ve in suite.values():
                ve.close()


