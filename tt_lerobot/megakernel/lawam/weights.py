"""Fast direct safetensors weight loader for LaWAM checkpoints (skips training-only LAM encoder/VQ/state_decoder).

Handles the Linux 7.0 + TT-KMD 2.9.0 MAP_PRIVATE RO-pin quirk by cloning every read tensor
into anonymous host memory rather than keeping file-backed mmap views alive.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import torch
from safetensors import safe_open

from .config import DEFAULT_DEMO_WEIGHTS_REPO, QWEN3_VL_REPO


@dataclass
class LaWAMWeights:
    ckpt_dir: Path
    config: Dict[str, Any]
    post_stats: Dict[str, Dict[str, torch.Tensor]]
    tensors: Dict[str, torch.Tensor]

    def get(self, key: str) -> torch.Tensor:
        return self.tensors[key]


_SKIP_SUBSTRINGS = (
    "lam.encoder.",
    "lam.vq.",
    "lam.state_decoder.",
    "flow.cfg_embeddings",
    "lam.vision_encoder.model.model.layer.11.",
    "lam.vision_encoder.model.norm.",
    "lam.vision_encoder.model.embeddings.mask_token",
)


def resolve_checkpoint_dir(repo_or_path: str = DEFAULT_DEMO_WEIGHTS_REPO, revision: Optional[str] = None) -> Path:
    p = Path(repo_or_path).expanduser()
    if p.is_dir() and (p / "model.safetensors").is_file():
        return p.resolve()
    from huggingface_hub import snapshot_download

    snap = snapshot_download(
        repo_id=repo_or_path,
        revision=revision,
        allow_patterns=[
            "model.safetensors",
            "config.json",
            "policy_preprocessor.json",
            "policy_postprocessor.json",
            "policy_preprocessor_step_3_normalizer_processor.safetensors",
            "policy_postprocessor_step_2_unnormalizer_processor.safetensors",
        ],
    )
    return Path(snap).resolve()


def resolve_tokenizer_path(tokenizer_dir: Optional[str] = None) -> Path:
    if tokenizer_dir:
        p = Path(tokenizer_dir).expanduser()
        if p.is_file():
            return p.resolve()
        if (p / "tokenizer.json").is_file():
            return (p / "tokenizer.json").resolve()
        raise FileNotFoundError(f"tokenizer.json not found at {tokenizer_dir}")
    from huggingface_hub import snapshot_download

    snap = snapshot_download(
        repo_id=QWEN3_VL_REPO,
        allow_patterns=["tokenizer.json"],
    )
    return (Path(snap) / "tokenizer.json").resolve()


def load_lawam_weights(
    repo_or_path: str = DEFAULT_DEMO_WEIGHTS_REPO,
    *,
    revision: Optional[str] = None,
) -> LaWAMWeights:
    ckpt_dir = resolve_checkpoint_dir(repo_or_path, revision=revision)
    cfg = json.loads((ckpt_dir / "config.json").read_text())

    # Load postprocessor unnormalizer stats
    post_stats: Dict[str, Dict[str, torch.Tensor]] = {}
    post_st_path = ckpt_dir / "policy_postprocessor_step_2_unnormalizer_processor.safetensors"
    if not post_st_path.is_file():
        post_st_path = ckpt_dir / "policy_preprocessor_step_3_normalizer_processor.safetensors"
    with safe_open(str(post_st_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            feat, stat = k.rsplit(".", 1)
            post_stats.setdefault(feat, {})[stat] = f.get_tensor(k).clone().float()

    # Load ONLY active inference tensors, cloned into anonymous RAM
    tensors: Dict[str, torch.Tensor] = {}
    with safe_open(str(ckpt_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if any(s in k for s in _SKIP_SUBSTRINGS):
                continue
            tensors[k] = f.get_tensor(k).clone()

    return LaWAMWeights(ckpt_dir=ckpt_dir, config=cfg, post_stats=post_stats, tensors=tensors)


def make_reader(weights: LaWAMWeights, prefix: str = "") -> Callable[[str], torch.Tensor]:
    def _rd(name: str) -> torch.Tensor:
        return weights.tensors[prefix + name]

    return _rd
