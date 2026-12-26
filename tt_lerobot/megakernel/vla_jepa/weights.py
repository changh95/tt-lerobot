# SPDX-License-Identifier: Apache-2.0
"""Fast direct safetensors weight loader for VLA-JEPA checkpoints (lerobot/VLA-JEPA-LIBERO & Pretrain).

Clones every read tensor into anonymous host RAM (avoiding Linux 7.0 + TT-KMD 2.9.0 MAP_PRIVATE RO-pin livelock)
and skips training-only tensors (lm_head, video_encoder, video_predictor, language_model.norm.weight).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

import torch
from safetensors import safe_open

from .config import (
    DEFAULT_DEMO_WEIGHTS_REPO,
    QWEN3_VL_REPO,
    REPO_REVISIONS,
    ServingConfig,
    load_serving_config,
)

PREFIX_VISION = "model.qwen.model.model.visual."
PREFIX_TEXT = "model.qwen.model.model.language_model."
PREFIX_HEAD = "model.action_model."

_SKIP_PREFIXES = (
    "model.qwen.model.lm_head.",
    "model.video_encoder.",
    "model.video_predictor.",
)
_SKIP_KEYS = (PREFIX_TEXT + "norm.weight",)

ALLOW_PATTERNS = [
    "model.safetensors",
    "config.json",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "policy_preprocessor_step_3_normalizer_processor.safetensors",
    "policy_postprocessor_step_2_unnormalizer_processor.safetensors",
]


@dataclass
class VLAJEPAWeights:
    ckpt_dir: Path
    serving_cfg: ServingConfig
    stats: Dict[str, Dict[str, torch.Tensor]]
    tensors: Dict[str, torch.Tensor]

    def get(self, key: str) -> torch.Tensor:
        return self.tensors[key]


def resolve_checkpoint_dir(
    repo_or_path: str = DEFAULT_DEMO_WEIGHTS_REPO,
    revision: Optional[str] = None,
) -> Path:
    p = Path(repo_or_path).expanduser()
    if p.is_dir() and (p / "model.safetensors").is_file():
        return p.resolve()
    from huggingface_hub import snapshot_download

    rev = revision if revision is not None else REPO_REVISIONS.get(repo_or_path)
    try:
        snap = snapshot_download(
            repo_id=repo_or_path,
            revision=rev,
            allow_patterns=ALLOW_PATTERNS,
            local_files_only=True,
        )
    except Exception:
        snap = snapshot_download(
            repo_id=repo_or_path,
            revision=rev,
            allow_patterns=ALLOW_PATTERNS,
        )
    return Path(snap).resolve()


def resolve_tokenizer_path(tokenizer_dir: Optional[str] = None) -> Path:
    candidates = [tokenizer_dir, os.environ.get("VLA_JEPA_TOKENIZER_DIR")]
    for cand in candidates:
        if cand:
            p = Path(cand).expanduser()
            if p.is_file():
                return p.resolve()
            if (p / "tokenizer.json").is_file():
                return (p / "tokenizer.json").resolve()
            raise FileNotFoundError(f"tokenizer.json not found at {cand}")

    # Check packaged local asset if present
    local_tok = Path(__file__).resolve().parent / "assets" / "tokenizer.json"
    if local_tok.is_file():
        return local_tok

    from huggingface_hub import snapshot_download

    snap = snapshot_download(
        repo_id=QWEN3_VL_REPO,
        allow_patterns=["tokenizer.json"],
    )
    return (Path(snap) / "tokenizer.json").resolve()


def load_vla_jepa_weights(
    repo_or_path: str = DEFAULT_DEMO_WEIGHTS_REPO,
    *,
    revision: Optional[str] = None,
) -> VLAJEPAWeights:
    ckpt_dir = resolve_checkpoint_dir(repo_or_path, revision=revision)
    serving_cfg = load_serving_config(ckpt_dir)

    stats: Dict[str, Dict[str, torch.Tensor]] = {}
    for fname in (
        "policy_preprocessor_step_3_normalizer_processor.safetensors",
        "policy_postprocessor_step_2_unnormalizer_processor.safetensors",
    ):
        st_path = ckpt_dir / fname
        if st_path.is_file():
            with safe_open(str(st_path), framework="pt", device="cpu") as f:
                for k in f.keys():
                    feat, stat = k.rsplit(".", 1)
                    stats.setdefault(feat, {})[stat] = f.get_tensor(k).clone().float()

    # Load ONLY active inference tensors, cloned into anonymous RAM
    tensors: Dict[str, torch.Tensor] = {}
    with safe_open(str(ckpt_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k in _SKIP_KEYS or any(k.startswith(p) for p in _SKIP_PREFIXES):
                continue
            tensors[k] = f.get_tensor(k).clone()

    return VLAJEPAWeights(
        ckpt_dir=ckpt_dir,
        serving_cfg=serving_cfg,
        stats=stats,
        tensors=tensors,
    )


def make_reader(weights: VLAJEPAWeights, prefix: str = "") -> Callable[[str], torch.Tensor]:
    def _rd(name: str) -> torch.Tensor:
        return weights.tensors[prefix + name]

    return _rd
