# SPDX-License-Identifier: Apache-2.0
"""Safe lazy safetensors loader for GR00T-N1.7-3B checkpoints (raw NVIDIA sharded & LeRobot single-file).

All tensors are cloned into anonymous RAM to avoid the Linux 7.0 + TT-KMD 2.9.0 MAP_PRIVATE mmap pin livelock.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch

from .config import (
    DEFAULT_EMBODIMENT,
    DEFAULT_LAYOUT,
    DEFAULT_WEIGHTS_REPO,
    DEFAULT_WEIGHTS_REVISION,
    LIBERO_LAYOUT,
    QWEN3_VL_REPO,
    QWEN3_VL_REVISION,
)

SNAPSHOT_PATTERNS = [
    "model.safetensors.index.json",
    "model-*.safetensors",
    "model.safetensors",
    "config.json",
    "processor_config.json",
    "statistics.json",
    "embodiment_id.json",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "policy_*.safetensors",
    "LICENSE",
]


def _hf_hub_cache() -> Path:
    if "HF_HUB_CACHE" in os.environ:
        return Path(os.environ["HF_HUB_CACHE"])
    if "HF_HOME" in os.environ:
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _has_weights(d: Path) -> bool:
    return d.is_dir() and (
        (d / "model.safetensors.index.json").is_file() or (d / "model.safetensors").is_file()
    )


def resolve_weights_dir(
    weights: str | Path = DEFAULT_WEIGHTS_REPO,
    revision: Optional[str] = None,
) -> Path:
    """Resolve local snapshot directory of a GR00T-N1.7 checkpoint (raw NVIDIA or LeRobot fine-tuned)."""
    p = Path(weights)
    if _has_weights(p):
        return p.resolve()
    repo = str(weights)
    if revision is None and repo == DEFAULT_WEIGHTS_REPO:
        revision = DEFAULT_WEIGHTS_REVISION
    if repo == DEFAULT_WEIGHTS_REPO:
        env_dir = os.environ.get("GR00T_WEIGHTS_DIR")
        if env_dir:
            ep = Path(env_dir).expanduser().resolve()
            if _has_weights(ep):
                return ep
    # Direct hub cache lookup first (zero network)
    snaps_root = _hf_hub_cache() / ("models--" + repo.replace("/", "--")) / "snapshots"
    if revision is not None:
        cached = snaps_root / revision
        if _has_weights(cached):
            return cached.resolve()
    elif snaps_root.is_dir():
        cands = sorted(
            (d for d in snaps_root.iterdir() if _has_weights(d)),
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        )
        if cands:
            return cands[0].resolve()
    from huggingface_hub import snapshot_download

    dl_kw: Dict[str, Any] = {"repo_id": repo, "allow_patterns": SNAPSHOT_PATTERNS}
    if revision is not None:
        dl_kw["revision"] = revision
    try:
        out = snapshot_download(**dl_kw, local_files_only=True)
    except Exception:
        out = snapshot_download(**dl_kw)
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
    """Lazy safetensors reader for raw NVIDIA sharded OR LeRobot single-file GR00T-N1.7 checkpoints."""

    def __init__(self, snapshot_dir: Path, embodiment: Optional[str] = None):
        from safetensors import safe_open

        self.snapshot_dir = Path(snapshot_dir).resolve()
        self.config: Dict[str, Any] = json.loads((self.snapshot_dir / "config.json").read_text())
        self.is_lerobot: bool = self.config.get("type") == "groot"

        self._handles: Dict[str, Any] = {}
        self.weight_map: Dict[str, str] = {}
        if (self.snapshot_dir / "model.safetensors.index.json").is_file():
            idx = json.loads((self.snapshot_dir / "model.safetensors.index.json").read_text())
            self.weight_map = dict(idx["weight_map"])
            for shard in sorted(set(self.weight_map.values())):
                self._handles[shard] = safe_open(str(self.snapshot_dir / shard), framework="pt", device="cpu")
        elif (self.snapshot_dir / "model.safetensors").is_file():
            h = safe_open(str(self.snapshot_dir / "model.safetensors"), framework="pt", device="cpu")
            self._handles["model.safetensors"] = h
            self.weight_map = {k: "model.safetensors" for k in h.keys()}
        else:
            raise FileNotFoundError(f"No model.safetensors[.index.json] in {self.snapshot_dir}")

        self._key_prefix = "_groot_model." if "_groot_model.action_head.vlln.weight" in self.weight_map else ""

        self.processor_kwargs: Dict[str, Any] = {}
        self.statistics: Dict[str, Any] = {}
        self.embodiment_ids: Dict[str, int] = {}
        self.lerobot_preprocessor: Optional[Dict[str, Any]] = None
        self.lerobot_postprocessor: Optional[Dict[str, Any]] = None
        self.lerobot_pre_stats: Dict[str, torch.Tensor] = {}
        self.lerobot_post_stats: Dict[str, torch.Tensor] = {}

        if self.is_lerobot:
            pre_path = self.snapshot_dir / "policy_preprocessor.json"
            post_path = self.snapshot_dir / "policy_postprocessor.json"
            self.lerobot_preprocessor = json.loads(pre_path.read_text())
            self.lerobot_postprocessor = json.loads(post_path.read_text())
            for step in self.lerobot_preprocessor.get("steps", []):
                rname = step.get("registry_name", "")
                cfg = step.get("config", {})
                if rname == "groot_n1_7_pack_inputs_v1":
                    self.embodiment_ids = {str(k): int(v) for k, v in cfg.get("embodiment_mapping", {}).items()}
                    sf = step.get("state_file")
                    if sf and (self.snapshot_dir / sf).is_file():
                        with safe_open(str(self.snapshot_dir / sf), framework="pt", device="cpu") as f:
                            self.lerobot_pre_stats = {k: f.get_tensor(k).contiguous().clone() for k in f.keys()}
            for step in self.lerobot_postprocessor.get("steps", []):
                sf = step.get("state_file")
                if sf and (self.snapshot_dir / sf).is_file():
                    with safe_open(str(self.snapshot_dir / sf), framework="pt", device="cpu") as f:
                        self.lerobot_post_stats = {k: f.get_tensor(k).contiguous().clone() for k in f.keys()}

            self.embodiment = str(embodiment or self.config.get("embodiment_tag") or "libero_sim")
            if self.embodiment not in self.embodiment_ids:
                raise KeyError(f"Unknown embodiment {self.embodiment!r}; available: {sorted(self.embodiment_ids)}")
            self.embodiment_id = int(self.embodiment_ids[self.embodiment])
            self.layout = LIBERO_LAYOUT if self.embodiment == "libero_sim" else DEFAULT_LAYOUT
        else:
            self.embodiment = str(embodiment or DEFAULT_EMBODIMENT)
            self.processor_kwargs = json.loads(
                (self.snapshot_dir / "processor_config.json").read_text()
            )["processor_kwargs"]
            self.statistics = json.loads((self.snapshot_dir / "statistics.json").read_text())
            self.embodiment_ids = {
                str(k): int(v) for k, v in json.loads((self.snapshot_dir / "embodiment_id.json").read_text()).items()
            }
            if self.embodiment not in self.embodiment_ids:
                raise KeyError(f"Unknown embodiment {self.embodiment!r}; available: {sorted(self.embodiment_ids)}")
            self.embodiment_id = int(self.embodiment_ids[self.embodiment])
            self.layout = LIBERO_LAYOUT if self.embodiment == "libero_sim" else DEFAULT_LAYOUT

    def _resolve_key(self, key: str) -> str:
        if key in self.weight_map:
            return key
        pref = self._key_prefix + key
        if pref in self.weight_map:
            return pref
        # Tied Qwen3-VL embeddings saved under lm_head.weight by safetensors when tie_word_embeddings=True
        if key == "backbone.model.model.language_model.embed_tokens.weight":
            for alt in (self._key_prefix + "backbone.model.lm_head.weight", "backbone.model.lm_head.weight"):
                if alt in self.weight_map:
                    return alt
        raise KeyError(f"Weight key {key!r} (or {pref!r}) not found in {self.snapshot_dir}")

    def has(self, key: str) -> bool:
        return key in self.weight_map or (self._key_prefix + key) in self.weight_map

    def get(self, key: str, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Read tensor cloned into anonymous RAM (safe on Linux 7.0 + TT-KMD 2.9.0)."""
        rk = self._resolve_key(key)
        shard = self.weight_map[rk]
        t = self._handles[shard].get_tensor(rk)
        if dtype is not None:
            return t.to(dtype).contiguous().clone()
        return t.contiguous().clone()

    def slot(self, key: str, embodiment_id: Optional[int] = None, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Read single embodiment slice ``tensor[e]`` without loading the other 31 slots."""
        e = self.embodiment_id if embodiment_id is None else int(embodiment_id)
        rk = self._resolve_key(key)
        shard = self.weight_map[rk]
        t = self._handles[shard].get_slice(rk)[e]
        if dtype is not None:
            return t.to(dtype).contiguous().clone()
        return t.contiguous().clone()

    def rows(self, key: str, lo: int, hi: int, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        rk = self._resolve_key(key)
        shard = self.weight_map[rk]
        t = self._handles[shard].get_slice(rk)[lo:hi]
        if dtype is not None:
            return t.to(dtype).contiguous().clone()
        return t.contiguous().clone()

    def reader(self) -> Callable[[str], torch.Tensor]:
        return lambda k: self.get(k)


def load_groot_n17_weights(
    weights: str | Path = DEFAULT_WEIGHTS_REPO,
    *,
    revision: Optional[str] = None,
    embodiment: Optional[str] = None,
) -> GR00TN17Weights:
    snap = resolve_weights_dir(weights, revision=revision)
    return GR00TN17Weights(snap, embodiment=embodiment)
