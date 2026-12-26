# SPDX-License-Identifier: Apache-2.0
"""Safe lazy safetensors loader for ``nvidia/GR00T-N1.7-3B`` (cloned into anonymous RAM to avoid Linux 7.0 mmap pin livelock)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch

from .config import (
    DEFAULT_EMBODIMENT,
    DEFAULT_WEIGHTS_REPO,
    DEFAULT_WEIGHTS_REVISION,
    QWEN3_VL_REPO,
    QWEN3_VL_REVISION,
)

SNAPSHOT_PATTERNS = [
    "model.safetensors.index.json",
    "model-*.safetensors",
    "config.json",
    "processor_config.json",
    "statistics.json",
    "embodiment_id.json",
    "LICENSE",
]


def _hf_hub_cache() -> Path:
    if "HF_HUB_CACHE" in os.environ:
        return Path(os.environ["HF_HUB_CACHE"])
    if "HF_HOME" in os.environ:
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def resolve_weights_dir(
    weights: str | Path = DEFAULT_WEIGHTS_REPO,
    revision: str = DEFAULT_WEIGHTS_REVISION,
) -> Path:
    """Resolve local snapshot directory of ``nvidia/GR00T-N1.7-3B`` (local path or HF hub cache)."""
    p = Path(weights)
    if p.is_dir() and (p / "model.safetensors.index.json").is_file():
        return p.resolve()
    env_dir = os.environ.get("GR00T_WEIGHTS_DIR")
    if env_dir:
        ep = Path(env_dir).expanduser().resolve()
        if (ep / "model.safetensors.index.json").is_file():
            return ep
    # Direct hub cache lookup first (zero network)
    repo = str(weights)
    cached = _hf_hub_cache() / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
    if (cached / "model.safetensors.index.json").is_file():
        return cached.resolve()
    from huggingface_hub import snapshot_download

    try:
        out = snapshot_download(
            repo_id=repo, revision=revision, allow_patterns=SNAPSHOT_PATTERNS, local_files_only=True
        )
    except Exception:
        out = snapshot_download(repo_id=repo, revision=revision, allow_patterns=SNAPSHOT_PATTERNS)
    return Path(out).resolve()


def resolve_tokenizer_path(tokenizer_dir: Optional[str | Path] = None) -> Path:
    """Locate ``tokenizer.json`` (preferred fast Rust tokenizer) or ``vocab.json`` directory."""
    candidates: List[Path] = []
    if tokenizer_dir is not None:
        candidates.append(Path(tokenizer_dir).expanduser())
    env_tok = os.environ.get("GR00T_TOKENIZER_DIR_N17") or os.environ.get("GR00T_TOKENIZER_DIR")
    if env_tok:
        candidates.append(Path(env_tok).expanduser())
    # Cached Qwen3-VL-2B-Instruct snapshot (exact byte-identical Apache-2.0 tokenizer.json!)
    qwen_snap = (
        _hf_hub_cache()
        / ("models--" + QWEN3_VL_REPO.replace("/", "--"))
        / "snapshots"
        / QWEN3_VL_REVISION
    )
    candidates.append(qwen_snap)
    for c in candidates:
        if c.is_file():
            return c
        if c.is_dir():
            if (c / "tokenizer.json").is_file():
                return c / "tokenizer.json"
            if (c / "vocab.json").is_file() and (c / "merges.txt").is_file():
                return c
    from huggingface_hub import snapshot_download

    out = Path(
        snapshot_download(
            repo_id=QWEN3_VL_REPO,
            revision=QWEN3_VL_REVISION,
            allow_patterns=["tokenizer.json", "tokenizer_config.json"],
        )
    )
    return (out / "tokenizer.json").resolve()


class GR00TN17Weights:
    """Lazy sharded safetensors reader for GR00T-N1.7-3B (+ statistics & processor configs)."""

    def __init__(self, snapshot_dir: Path, embodiment: str = DEFAULT_EMBODIMENT):
        from safetensors import safe_open

        self.snapshot_dir = Path(snapshot_dir).resolve()
        self.embodiment = str(embodiment)
        idx = json.loads((self.snapshot_dir / "model.safetensors.index.json").read_text())
        self.weight_map: Dict[str, str] = idx["weight_map"]
        self._handles: Dict[str, Any] = {}
        for shard in sorted(set(self.weight_map.values())):
            self._handles[shard] = safe_open(str(self.snapshot_dir / shard), framework="pt", device="cpu")

        self.config: Dict[str, Any] = json.loads((self.snapshot_dir / "config.json").read_text())
        self.processor_kwargs: Dict[str, Any] = json.loads(
            (self.snapshot_dir / "processor_config.json").read_text()
        )["processor_kwargs"]
        self.statistics: Dict[str, Any] = json.loads((self.snapshot_dir / "statistics.json").read_text())
        self.embodiment_ids: Dict[str, int] = {
            str(k): int(v) for k, v in json.loads((self.snapshot_dir / "embodiment_id.json").read_text()).items()
        }
        if self.embodiment not in self.embodiment_ids:
            raise KeyError(f"Unknown embodiment {self.embodiment!r}; available: {sorted(self.embodiment_ids)}")
        self.embodiment_id = int(self.embodiment_ids[self.embodiment])

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def get(self, key: str, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Read tensor cloned into anonymous RAM (safe on Linux 7.0 + TT-KMD 2.9.0)."""
        shard = self.weight_map[key]
        t = self._handles[shard].get_tensor(key)
        if dtype is not None:
            return t.to(dtype).contiguous().clone()
        return t.contiguous().clone()

    def slot(self, key: str, embodiment_id: Optional[int] = None, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Read single embodiment slice ``tensor[e]`` without loading the other 31 slots."""
        e = self.embodiment_id if embodiment_id is None else int(embodiment_id)
        shard = self.weight_map[key]
        t = self._handles[shard].get_slice(key)[e]
        if dtype is not None:
            return t.to(dtype).contiguous().clone()
        return t.contiguous().clone()

    def rows(self, key: str, lo: int, hi: int, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        shard = self.weight_map[key]
        t = self._handles[shard].get_slice(key)[lo:hi]
        if dtype is not None:
            return t.to(dtype).contiguous().clone()
        return t.contiguous().clone()

    def reader(self) -> Callable[[str], torch.Tensor]:
        return lambda k: self.get(k)


def load_groot_n17_weights(
    weights: str | Path = DEFAULT_WEIGHTS_REPO,
    *,
    revision: str = DEFAULT_WEIGHTS_REVISION,
    embodiment: str = DEFAULT_EMBODIMENT,
) -> GR00TN17Weights:
    snap = resolve_weights_dir(weights, revision=revision)
    return GR00TN17Weights(snap, embodiment=embodiment)
