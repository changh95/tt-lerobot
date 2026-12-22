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


def _read_replicated_param(tensor: Any, chips: int, composer: Any = None) -> np.ndarray:
    """Read shard 0 of a replicated ``ttml.autograd.Tensor`` as contiguous float32 numpy array."""
    import ttnn

    if chips > 1 and composer is not None:
        full = tensor.to_numpy(ttnn.DataType.FLOAT32, composer=composer)
        chunk = full.shape[0] // chips
        return np.array(full[:chunk], dtype=np.float32, copy=True, order="C")
    return np.array(tensor.to_numpy(ttnn.DataType.FLOAT32), dtype=np.float32, copy=True, order="C")


def _write_replicated_param(tensor: Any, arr: np.ndarray) -> None:
    """Upload a contiguous numpy array to a replicated ``ttml.autograd.Tensor`` (1 or 4 chips)."""
    import ttml
    import ttnn

    uploaded = ttml.autograd.Tensor.from_numpy(
        np.array(arr, dtype=np.float32, copy=True, order="C"),
        ttnn.Layout.TILE,
        ttnn.DataType.BFLOAT16,
    )
    tensor.set_value(uploaded.get_value())


def save_training_state(
    ckpt_dir: str | Path,
    *,
    step: int,
    trainable_params: Dict[str, Any],
    optimizer: Any,
    chips: int,
    rng: np.random.Generator,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save trainable weights, ``ttml`` AdamW moments/step counter, and RNG state for exact resume."""
    import ttml

    out = Path(ckpt_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = ttml.autograd.AutoContext.get_instance().get_device()
    composer = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0) if chips > 1 else None

    tensors: Dict[str, np.ndarray] = {}
    for name, p in trainable_params.items():
        tensors[f"param::{name}"] = _read_replicated_param(p, chips, composer)

    opt_sd = optimizer.get_state_dict()
    for state_key in ("exp_avg", "exp_avg_sq"):
        if state_key in opt_sd:
            for name, t in opt_sd[state_key].items():
                tensors[f"{state_key}::{name}"] = _read_replicated_param(t, chips, composer)

    st_save_numpy(tensors, str(out / "training_state.safetensors"))

    rng_state = rng.bit_generator.state
    meta = {
        "step": int(step),
        "optimizer_steps": int(optimizer.get_steps()),
        "chips": int(chips),
        "numpy_rng_state": rng_state,
        "torch_rng_state_hex": torch.get_rng_state().numpy().tobytes().hex(),
        "extra": extra_meta or {},
    }
    (out / "training_state.json").write_text(json.dumps(meta, indent=2))
    return out


def load_training_state(
    ckpt_dir: str | Path,
    *,
    trainable_params: Dict[str, Any],
    optimizer: Any,
    rng: np.random.Generator,
) -> int:
    """Restore trainable weights, ``ttml`` AdamW moments/step counter, and RNG state.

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
    for state_key in ("exp_avg", "exp_avg_sq"):
        if state_key in opt_sd:
            for name, t in opt_sd[state_key].items():
                key = f"{state_key}::{name}"
                if key in tensors:
                    _write_replicated_param(t, tensors[key])
                    restored_opt += 1

    opt_steps = int(meta.get("optimizer_steps", meta["step"]))
    opt_sd["steps"] = opt_steps
    optimizer.set_state_dict(opt_sd)
    optimizer.set_steps(opt_steps)

    if "numpy_rng_state" in meta:
        rng.bit_generator.state = meta["numpy_rng_state"]
    if "torch_rng_state_hex" in meta:
        raw_bytes = bytes.fromhex(meta["torch_rng_state_hex"])
        torch.set_rng_state(torch.from_numpy(np.frombuffer(raw_bytes, dtype=np.uint8).copy()))

    start_step = int(meta["step"])
    print(
        f"[resume] Restored step={start_step} (opt_steps={opt_steps}, "
        f"params={restored_params}, adamw_moments={restored_opt}) from {src}"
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
    delta_timestamps: Optional[Dict[str, list[float]]] = None,
    streaming: bool = False,
    buffer_size: int = 1000,
    seed: int = 42,
) -> Any:
    """Instantiate either ``LeRobotDataset`` (local/cached) or ``StreamingLeRobotDataset`` (zero-download)."""
    if streaming:
        from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset

        return StreamingLeRobotDataset(
            repo_id,
            root=root,
            episodes=episodes,
            delta_timestamps=delta_timestamps,
            shuffle=True,
            buffer_size=buffer_size,
            seed=seed,
        )
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset(
        repo_id,
        root=root,
        episodes=episodes,
        delta_timestamps=delta_timestamps,
    )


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

