# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Self-contained weight & preprocessor loader for LeRobot pi0 checkpoints.

Handles both Hugging Face repo IDs (e.g. ``lerobot/pi0_libero_finetuned_v044``, ``lerobot/pi0_base``)
and local snapshot directories. Clones large safetensors tensors into anonymous RAM to avoid
Linux 7.0 + TT-KMD 2.9.0 ``MAP_PRIVATE`` read-only pin stalls when uploading to Blackhole.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import torch
from safetensors.torch import load_file as safetensors_load_file


def resolve_checkpoint_dir(repo_or_path: Union[str, Path]) -> Path:
    """Resolve a local path or HF Hub repo ID to a local directory containing ``model.safetensors``."""
    p = Path(repo_or_path)
    if p.exists() and (p / "model.safetensors").is_file():
        return p.resolve()

    from huggingface_hub import snapshot_download

    snap = snapshot_download(
        repo_id=str(repo_or_path),
        allow_patterns=["*.json", "*.safetensors"],
        token=os.environ.get("HF_TOKEN"),
    )
    return Path(snap).resolve()


def load_pi0_config(checkpoint_dir: Union[str, Path]) -> Dict[str, Any]:
    cfg_path = Path(checkpoint_dir) / "config.json"
    if cfg_path.is_file():
        return json.loads(cfg_path.read_text())
    return {}


def categorize_pi0_weights(state_dict: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, torch.Tensor]]:
    """Categorize a LeRobot / OpenPI pi0 state dict into the 5 megakernel weight groups."""
    cat: Dict[str, Dict[str, torch.Tensor]] = {
        "pi0_projections": {},
        "vlm_language": {},
        "vlm_vision": {},
        "vlm_projector": {},
        "action_expert": {},
    }

    for raw_key, value in state_dict.items():
        # Strip optional leading "model." prefix used by LeRobot PI0Policy checkpoints
        key = raw_key[6:] if raw_key.startswith("model.") else raw_key

        if key.startswith(("action_in_proj.", "action_out_proj.", "state_proj.", "action_time_mlp_")):
            cat["pi0_projections"][key] = value
        elif key.startswith("time_mlp_in."):
            cat["pi0_projections"][key.replace("time_mlp_in.", "action_time_mlp_in.", 1)] = value
        elif key.startswith("time_mlp_out."):
            cat["pi0_projections"][key.replace("time_mlp_out.", "action_time_mlp_out.", 1)] = value
        elif "paligemma.model.language_model." in key:
            new_key = key.split("paligemma.model.language_model.", 1)[1]
            cat["vlm_language"][f"model.{new_key}"] = value
        elif "paligemma.lm_head." in key:
            new_key = key.split("paligemma.", 1)[1]
            cat["vlm_language"][new_key] = value
        elif "paligemma.model.vision_tower." in key:
            new_key = key.split("paligemma.model.vision_tower.", 1)[1]
            if not new_key.startswith("vision_model."):
                new_key = f"vision_model.{new_key}"
            cat["vlm_vision"][new_key] = value
        elif "paligemma.model.multi_modal_projector." in key:
            new_key = key.split("paligemma.model.multi_modal_projector.", 1)[1]
            cat["vlm_projector"][new_key] = value
        elif "gemma_expert." in key:
            new_key = key.split("gemma_expert.", 1)[1]
            cat["action_expert"][new_key] = value

    # Tied embeddings fallback (lm_head.weight <-> model.embed_tokens.weight)
    if "model.embed_tokens.weight" not in cat["vlm_language"] and "lm_head.weight" in cat["vlm_language"]:
        cat["vlm_language"]["model.embed_tokens.weight"] = cat["vlm_language"]["lm_head.weight"]

    # Validate required pi0 projection keys
    required = (
        "state_proj.weight",
        "state_proj.bias",
        "action_in_proj.weight",
        "action_in_proj.bias",
        "action_time_mlp_in.weight",
        "action_time_mlp_in.bias",
        "action_time_mlp_out.weight",
        "action_time_mlp_out.bias",
        "action_out_proj.weight",
        "action_out_proj.bias",
    )
    missing = [k for k in required if k not in cat["pi0_projections"]]
    if missing:
        raise KeyError(f"Checkpoint is missing required pi0 projection weights: {missing}")

    return cat


def load_categorized_weights(repo_or_path: Union[str, Path]) -> Tuple[Path, Dict[str, Any], Dict[str, Dict[str, torch.Tensor]]]:
    """Load config and categorized weights from a checkpoint directory or HF repo."""
    ckpt_dir = resolve_checkpoint_dir(repo_or_path)
    cfg = load_pi0_config(ckpt_dir)
    sd = safetensors_load_file(str(ckpt_dir / "model.safetensors"), device="cpu")
    cat = categorize_pi0_weights(sd)
    return ckpt_dir, cfg, cat


def load_normalizer_stats(checkpoint_dir: Union[str, Path]) -> Dict[str, Dict[str, torch.Tensor]]:
    """Load state & action normalization statistics from LeRobot's ``policy_preprocessor.json`` / ``policy_postprocessor.json``."""
    ckpt = Path(checkpoint_dir)
    stats: Dict[str, Dict[str, torch.Tensor]] = {"pre": {}, "post": {}}

    pre_json = ckpt / "policy_preprocessor.json"
    if pre_json.is_file():
        pre_cfg = json.loads(pre_json.read_text())
        for step in pre_cfg.get("steps", []):
            if step.get("registry_name") == "normalizer_processor" and step.get("state_file"):
                sf = ckpt / step["state_file"]
                if sf.is_file():
                    stats["pre"] = {k: v.float().clone() for k, v in safetensors_load_file(str(sf)).items()}
                stats["pre_config"] = step.get("config", {})

    post_json = ckpt / "policy_postprocessor.json"
    if post_json.is_file():
        post_cfg = json.loads(post_json.read_text())
        for step in post_cfg.get("steps", []):
            if step.get("registry_name") == "unnormalizer_processor" and step.get("state_file"):
                sf = ckpt / step["state_file"]
                if sf.is_file():
                    stats["post"] = {k: v.float().clone() for k, v in safetensors_load_file(str(sf)).items()}
                stats["post_config"] = step.get("config", {})

    return stats
