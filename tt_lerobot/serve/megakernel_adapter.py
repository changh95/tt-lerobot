"""Universal Blackhole Megakernel Serving Adapter for ALL 23 supported policies.

Wires all 22 in-tree modular persistent ``ttnn.generic_op`` megakernels
(``tt_lerobot/megakernel/*``) plus ``pi05`` (``changh95/tt-pi-0.5``) into LeRobot's
unified serving, evaluation, rollout, and cluster stack:

  - ``tt-lerobot-policy-server`` (Zenoh + ``PolicyRunner`` + ``SessionWorker``)
  - ``tt-lerobot-eval`` (upstream ``EvalPipelineConfig`` + legacy CLI)
  - ``tt-lerobot-rollout`` (upstream ``RolloutConfig``)
  - ``tt-lerobot-cluster`` (multi-chip QuietBox 2 orchestrator)
  - Standalone unified FastAPI HTTP server (``create_megakernel_app`` / ``launch_megakernel_server``)

STRICT ZERO-UMD IMPORT INVARIANT:
  Importing this module MUST NEVER import ``ttnn`` or ``ttml`` at module top level.
  All Blackhole runtime imports happen lazily inside constructors / inference methods.
"""

from __future__ import annotations

import base64
import importlib
import io
import json
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pretrained import PreTrainedPolicy

from tt_lerobot.megakernel.registry import MEGAKERNEL_CATALOG

# ---------------------------------------------------------------------------
# Zero-UMD Policy Discovery & Specification Table (all 23 policies)
# ---------------------------------------------------------------------------

SUPPORTED_MEGAKERNEL_POLICIES: frozenset[str] = frozenset({"pi05", *MEGAKERNEL_CATALOG.keys()})
TTML_RTC_POLICIES: frozenset[str] = frozenset({"pi05", "pi0", "smolvla"})
NATIVE_LEROBOT_MEGAKERNEL_POLICIES: frozenset[str] = frozenset({"pi05", "pi0", "smolvla"})
MEGAKERNEL_ONLY_POLICIES: frozenset[str] = frozenset(
    set(MEGAKERNEL_CATALOG.keys()) - NATIVE_LEROBOT_MEGAKERNEL_POLICIES
)

_DEFAULT_CAM0_ALIASES: Tuple[str, ...] = (
    "observation.images.image",
    "observation.images.camera1",
    "observation.images.front",
    "observation.images.base_0_rgb",
    "observation.images.agentview",
    "observation.images.up",
    "observation.images.top",
    "observation.images.cam_high",
    "observation.images.face_view",
    "observation.images.exterior_image_1_left",
    "observation.images.left_stereo",
)
_DEFAULT_CAM1_ALIASES: Tuple[str, ...] = (
    "observation.images.image2",
    "observation.images.camera2",
    "observation.images.wrist_image",
    "observation.images.wrist",
    "observation.images.left_wrist_0_rgb",
    "observation.images.eye_in_hand",
    "observation.images.side",
    "observation.images.cam_left_wrist",
    "observation.images.right_wrist_view",
    "observation.images.wrist_image_left",
    "observation.images.right_stereo",
)
_DEFAULT_CAM2_ALIASES: Tuple[str, ...] = (
    "observation.images.cam_right_wrist",
    "observation.images.right_wrist_0_rgb",
    "observation.images.camera3",
    "observation.images.image3",
    "observation.images.right_wrist",
)


@dataclass(frozen=True)
class MegakernelPolicySpec:
    """Zero-UMD static descriptor for one of the 22 in-tree modular persistent megakernels."""

    policy_type: str
    module_path: str
    class_name: str
    loader_kind: str  # "from_pretrained" | "init" | "device_then_init" | "kwargs_init"
    default_weights: str
    default_chunk_size: int
    default_n_action_steps: int
    default_action_dim: int = 7
    default_num_cameras: int = 2
    needs_state: bool = True
    is_streaming: bool = False
    has_warmup_kwarg: bool = True
    camera_aliases: Tuple[Tuple[str, ...], ...] = (
        _DEFAULT_CAM0_ALIASES,
        _DEFAULT_CAM1_ALIASES,
        _DEFAULT_CAM2_ALIASES,
    )


MEGAKERNEL_POLICY_SPECS: Dict[str, MegakernelPolicySpec] = {
    "pi0": MegakernelPolicySpec(
        policy_type="pi0",
        module_path="tt_lerobot.megakernel.pi0.model",
        class_name="PI0Megakernel",
        loader_kind="init",
        default_weights=MEGAKERNEL_CATALOG["pi0"].demo_weights,
        default_chunk_size=50,
        default_n_action_steps=8,
        default_action_dim=7,
        needs_state=True,
        is_streaming=False,
        has_warmup_kwarg=False,
    ),
    "smolvla": MegakernelPolicySpec(
        policy_type="smolvla",
        module_path="tt_lerobot.megakernel.smolvla.model",
        class_name="SmolVLAMegakernel",
        loader_kind="from_pretrained",
        default_weights=MEGAKERNEL_CATALOG["smolvla"].demo_weights,
        default_chunk_size=50,
        default_n_action_steps=10,
        default_action_dim=7,
        needs_state=True,
        is_streaming=False,
        has_warmup_kwarg=True,
    ),
    "pi0_fast": MegakernelPolicySpec(
        policy_type="pi0_fast",
        module_path="tt_lerobot.megakernel.pi0_fast.runner",
        class_name="PI0FastPolicyRunner",
        loader_kind="device_then_init",
        default_weights=MEGAKERNEL_CATALOG["pi0_fast"].demo_weights,
        default_chunk_size=10,
        default_n_action_steps=10,
        default_action_dim=7,
        needs_state=True,
        is_streaming=False,
        has_warmup_kwarg=False,
    ),
    "lawam": MegakernelPolicySpec(
        policy_type="lawam",
        module_path="tt_lerobot.megakernel.lawam.model",
        class_name="LaWAMMegakernelModel",
        loader_kind="init",
        default_weights=MEGAKERNEL_CATALOG["lawam"].demo_weights,
        default_chunk_size=8,
        default_n_action_steps=8,
        default_action_dim=7,
        needs_state=False,
        is_streaming=False,
        has_warmup_kwarg=False,
    ),
    "evo1": MegakernelPolicySpec(
        policy_type="evo1",
        module_path="tt_lerobot.megakernel.evo1.model",
        class_name="Evo1Megakernel",
        loader_kind="init",
        default_weights=MEGAKERNEL_CATALOG["evo1"].demo_weights,
        default_chunk_size=50,
        default_n_action_steps=14,
        default_action_dim=7,
        needs_state=True,
        is_streaming=False,
        has_warmup_kwarg=False,
    ),
    "dm05": MegakernelPolicySpec(
        policy_type="dm05",
        module_path="tt_lerobot.megakernel.dm05.model",
        class_name="DM05Megakernel",
        loader_kind="from_pretrained",
        default_weights=MEGAKERNEL_CATALOG["dm05"].demo_weights,
        default_chunk_size=10,
        default_n_action_steps=10,
        default_action_dim=7,
        needs_state=True,
        is_streaming=False,
        has_warmup_kwarg=True,
    ),
    "g05": MegakernelPolicySpec(
        policy_type="g05",
        module_path="tt_lerobot.megakernel.g05.model",
        class_name="G05Megakernel",
        loader_kind="from_pretrained",
        default_weights=MEGAKERNEL_CATALOG["g05"].demo_weights,
        default_chunk_size=32,
        default_n_action_steps=10,
        default_action_dim=7,
        needs_state=True,
        is_streaming=False,
        has_warmup_kwarg=True,
    ),
    "molmoact2": MegakernelPolicySpec(
        policy_type="molmoact2",
        module_path="tt_lerobot.megakernel.molmoact2.model",
        class_name="MolmoAct2Megakernel",
        loader_kind="init",
        default_weights=MEGAKERNEL_CATALOG["molmoact2"].demo_weights,
        default_chunk_size=10,
        default_n_action_steps=10,
        default_action_dim=7,
        needs_state=True,
        is_streaming=False,
        has_warmup_kwarg=False,
    ),
    "lingbot_va": MegakernelPolicySpec(
        policy_type="lingbot_va",
        module_path="tt_lerobot.megakernel.lingbot_va.model",
        class_name="LingBotVAMegakernel",
        loader_kind="from_pretrained",
        default_weights=MEGAKERNEL_CATALOG["lingbot_va"].demo_weights,
        default_chunk_size=16,
        default_n_action_steps=16,
        default_action_dim=7,
        needs_state=False,
        is_streaming=True,
        has_warmup_kwarg=True,
    ),
    "cosmos3_edge": MegakernelPolicySpec(
        policy_type="cosmos3_edge",
        module_path="tt_lerobot.megakernel.cosmos3_edge.model",
        class_name="Cosmos3EdgeMegakernel",
        loader_kind="from_pretrained",
        default_weights=MEGAKERNEL_CATALOG["cosmos3_edge"].demo_weights,
        default_chunk_size=16,
        default_n_action_steps=16,
        default_action_dim=7,
        needs_state=False,
        is_streaming=False,
        has_warmup_kwarg=True,
    ),
    "fastwam": MegakernelPolicySpec(
        policy_type="fastwam",
        module_path="tt_lerobot.megakernel.fastwam.model",
        class_name="FastWAMMegakernelModel",
        loader_kind="init",
        default_weights=MEGAKERNEL_CATALOG["fastwam"].demo_weights,
        default_chunk_size=32,
        default_n_action_steps=10,
        default_action_dim=7,
        needs_state=True,
        is_streaming=False,
        has_warmup_kwarg=False,
    ),
    "longwam": MegakernelPolicySpec(
        policy_type="longwam",
        module_path="tt_lerobot.megakernel.longwam.model",
        class_name="LongWAMMegakernel",
        loader_kind="from_pretrained",
        default_weights=MEGAKERNEL_CATALOG["longwam"].demo_weights,
        default_chunk_size=80,
        default_n_action_steps=10,
        default_action_dim=7,
        needs_state=True,
        is_streaming=True,
        has_warmup_kwarg=True,
    ),
    "cosmos3_nano": MegakernelPolicySpec(
        policy_type="cosmos3_nano",
        module_path="tt_lerobot.megakernel.cosmos3_nano.model",
        class_name="Cosmos3NanoMegakernel",
        loader_kind="from_pretrained",
        default_weights=MEGAKERNEL_CATALOG["cosmos3_nano"].demo_weights,
        default_chunk_size=16,
        default_n_action_steps=16,
        default_action_dim=7,
        needs_state=False,
        is_streaming=False,
        has_warmup_kwarg=True,
    ),
    "xvla": MegakernelPolicySpec(
        policy_type="xvla",
        module_path="tt_lerobot.megakernel.xvla.model",
        class_name="XVLAMegakernel",
        loader_kind="from_pretrained",
        default_weights=MEGAKERNEL_CATALOG["xvla"].demo_weights,
        default_chunk_size=30,
        default_n_action_steps=30,
        default_action_dim=7,
        default_num_cameras=2,
        needs_state=True,
        is_streaming=False,
        has_warmup_kwarg=True,
    ),
    "vla_jepa": MegakernelPolicySpec(
        policy_type="vla_jepa",
        module_path="tt_lerobot.megakernel.vla_jepa.model",
        class_name="VLAJEPAMegakernel",
        loader_kind="from_pretrained",
        default_weights=MEGAKERNEL_CATALOG["vla_jepa"].demo_weights,
        default_chunk_size=7,
        default_n_action_steps=7,
        default_action_dim=7,
        default_num_cameras=2,
        needs_state=True,
        is_streaming=False,
        has_warmup_kwarg=True,
    ),
    "groot": MegakernelPolicySpec(
        policy_type="groot",
        module_path="tt_lerobot.megakernel.groot_n17.model",
        class_name="GR00TN17Megakernel",
        loader_kind="from_pretrained",
        default_weights=MEGAKERNEL_CATALOG["groot"].demo_weights,
        default_chunk_size=40,
        default_n_action_steps=40,
        default_action_dim=17,
        default_num_cameras=2,
        needs_state=True,
        is_streaming=False,
        has_warmup_kwarg=False,
    ),
    "rdt2": MegakernelPolicySpec(
        policy_type="rdt2",
        module_path="tt_lerobot.megakernel.rdt2.model",
        class_name="RDT2Megakernel",
        loader_kind="kwargs_init",
        default_weights=MEGAKERNEL_CATALOG["rdt2"].demo_weights,
        default_chunk_size=24,
        default_n_action_steps=24,
        default_action_dim=20,
        default_num_cameras=2,
        needs_state=True,
        is_streaming=False,
        has_warmup_kwarg=False,
    ),
    "fineart_vla": MegakernelPolicySpec(
        policy_type="fineart_vla",
        module_path="tt_lerobot.megakernel.fineart_vla.model",
        class_name="FineARTVLAMegakernel",
        loader_kind="from_pretrained",
        default_weights=MEGAKERNEL_CATALOG["fineart_vla"].demo_weights,
        default_chunk_size=50,
        default_n_action_steps=50,
        default_action_dim=14,
        default_num_cameras=3,
        needs_state=True,
        is_streaming=False,
        has_warmup_kwarg=False,
    ),
    "nat_vla": MegakernelPolicySpec(
        policy_type="nat_vla",
        module_path="tt_lerobot.megakernel.nat_vla.model",
        class_name="NATVLAMegakernel",
        loader_kind="from_pretrained",
        default_weights=MEGAKERNEL_CATALOG["nat_vla"].demo_weights,
        default_chunk_size=32,
        default_n_action_steps=32,
        default_action_dim=7,
        default_num_cameras=2,
        needs_state=True,
        is_streaming=False,
        has_warmup_kwarg=True,
    ),
    "eo1": MegakernelPolicySpec(
        policy_type="eo1",
        module_path="tt_lerobot.megakernel.eo1.model",
        class_name="EO1Megakernel",
        loader_kind="from_pretrained",
        default_weights=MEGAKERNEL_CATALOG["eo1"].demo_weights,
        default_chunk_size=16,
        default_n_action_steps=16,
        default_action_dim=7,
        default_num_cameras=2,
        needs_state=True,
        is_streaming=False,
        has_warmup_kwarg=True,
    ),
    "wall_oss_05": MegakernelPolicySpec(
        policy_type="wall_oss_05",
        module_path="tt_lerobot.megakernel.wall_oss_05.model",
        class_name="WallOSS05Megakernel",
        loader_kind="from_pretrained",
        default_weights=MEGAKERNEL_CATALOG["wall_oss_05"].demo_weights,
        default_chunk_size=32,
        default_n_action_steps=32,
        default_action_dim=26,
        default_num_cameras=2,
        needs_state=True,
        is_streaming=False,
        has_warmup_kwarg=True,
    ),
    "lingbot_vla_v2": MegakernelPolicySpec(
        policy_type="lingbot_vla_v2",
        module_path="tt_lerobot.megakernel.lingbot_vla_v2.model",
        class_name="LingBotVLAv2Megakernel",
        loader_kind="from_pretrained",
        default_weights=MEGAKERNEL_CATALOG["lingbot_vla_v2"].demo_weights,
        default_chunk_size=50,
        default_n_action_steps=50,
        default_action_dim=14,
        default_num_cameras=3,
        needs_state=True,
        is_streaming=False,
        has_warmup_kwarg=True,
    ),
}


def is_megakernel_available(
    policy_type: Optional[str],
    *,
    backend: Any = None,
    backend_spec: Optional[str] = None,
    repo_path: Optional[str | Path] = None,
) -> bool:
    """Zero-UMD check whether a Blackhole persistent megakernel is available for ``policy_type``.

    Never imports ``ttnn`` or ``ttml``.
    """
    if not policy_type:
        return False
    pt = str(policy_type).strip().lower()
    if pt == "pi05":
        from .tt_pi05_adapter import is_pi05_megakernel_available

        return is_pi05_megakernel_available(
            backend=backend,
            backend_spec=backend_spec,
            repo_path=repo_path,
        )
    entry = MEGAKERNEL_CATALOG.get(pt)
    if entry is None:
        return False
    mk_dir = Path(__file__).resolve().parents[1] / "megakernel" / entry.package_subdir
    if not (mk_dir / "model.py").is_file():
        return False
    if pt == "pi0_fast" and not (mk_dir / "runner.py").is_file():
        return False
    return True


# ---------------------------------------------------------------------------
# Zero-UMD Config & Checkpoint Metadata Helpers
# ---------------------------------------------------------------------------


@dataclass
class MegakernelPolicyConfig(PreTrainedConfig):
    """Lightweight ``PreTrainedConfig`` fallback for megakernel checkpoints with non-standard extra keys."""

    policy_type: str = "megakernel"
    chunk_size: int = 10
    n_action_steps: int = 10

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.device:
            self.device = "cpu"

    @property
    def type(self) -> str:  # type: ignore[override]
        return self.policy_type

    def get_optimizer_preset(self):
        return None

    def get_scheduler_preset(self):
        return None

    def validate_features(self) -> None:
        return None

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> List[int]:
        return list(range(int(self.chunk_size)))

    @property
    def reward_delta_indices(self) -> None:
        return None


def _resolve_json_file(repo_or_path: Union[str, Path], filename: str) -> Optional[Path]:
    p = Path(str(repo_or_path)).expanduser()
    if p.is_dir():
        cand = p / filename
        return cand if cand.is_file() else None
    try:
        from huggingface_hub import hf_hub_download

        try:
            return Path(hf_hub_download(str(repo_or_path), filename, local_files_only=True))
        except Exception:
            return Path(hf_hub_download(str(repo_or_path), filename))
    except Exception:
        return None


def peek_policy_type(repo_or_path: Union[str, Path]) -> Optional[str]:
    """Read ``type`` from a checkpoint's ``config.json`` with zero UMD / weight loading."""
    cfg_path = _resolve_json_file(repo_or_path, "config.json")
    if cfg_path is None:
        return None
    try:
        raw = json.loads(cfg_path.read_text())
        val = raw.get("type")
        return str(val).strip().lower() if val else None
    except Exception:
        return None


def read_checkpoint_rename_map(repo_or_path: Union[str, Path]) -> Dict[str, str]:
    """Read any built-in ``RenameObservationsProcessorStep`` ``rename_map`` from ``policy_preprocessor.json``."""
    pre_path = _resolve_json_file(repo_or_path, "policy_preprocessor.json")
    if pre_path is None:
        return {}
    try:
        data = json.loads(pre_path.read_text())
        for step in data.get("steps", []):
            if step.get("registry_name") == "rename_observations_processor":
                rm = step.get("config", {}).get("rename_map")
                if isinstance(rm, dict):
                    return {str(k): str(v) for k, v in rm.items()}
    except Exception:
        pass
    return {}


def _parse_feature_dict(raw_feats: Optional[Mapping[str, Any]]) -> Dict[str, PolicyFeature]:
    out: Dict[str, PolicyFeature] = {}
    if not isinstance(raw_feats, Mapping):
        return out
    for k, v in raw_feats.items():
        if isinstance(v, PolicyFeature):
            out[str(k)] = v
        elif isinstance(v, Mapping):
            ftype_raw = v.get("type", "STATE")
            try:
                ftype = ftype_raw if isinstance(ftype_raw, FeatureType) else FeatureType[str(ftype_raw).upper()]
            except Exception:
                try:
                    ftype = FeatureType(str(ftype_raw).lower())
                except Exception:
                    ftype = FeatureType.STATE
            shape = tuple(int(x) for x in (v.get("shape") or ()))
            out[str(k)] = PolicyFeature(type=ftype, shape=shape)
    return out


def load_policy_config_safe(
    repo_or_path: Union[str, Path],
    *,
    trust_remote_code: bool = False,
    policy_type_override: Optional[str] = None,
) -> PreTrainedConfig:
    """Load ``PreTrainedConfig`` cleanly, gracefully handling checkpoints with extra non-schema keys (e.g. MolmoAct2)."""
    path_str = str(repo_or_path)
    try:
        cfg = PreTrainedConfig.from_pretrained(path_str, trust_remote_code=trust_remote_code)
        cfg.pretrained_path = Path(path_str) if Path(path_str).exists() else path_str
        return cfg
    except Exception as orig_exc:
        cfg_file = _resolve_json_file(repo_or_path, "config.json")
        if cfg_file is None:
            raise orig_exc
        raw = json.loads(cfg_file.read_text())
        ptype = str(policy_type_override or raw.get("type") or "").strip().lower()
        spec = MEGAKERNEL_POLICY_SPECS.get(ptype)
        if spec is None and ptype != "pi05":
            raise orig_exc
        chunk_size = int(raw.get("chunk_size") or (spec.default_chunk_size if spec else 10))
        n_action_steps = int(raw.get("n_action_steps") or (spec.default_n_action_steps if spec else chunk_size))
        cfg = MegakernelPolicyConfig(
            policy_type=ptype,
            chunk_size=chunk_size,
            n_action_steps=min(n_action_steps, chunk_size),
            device="cpu",
            input_features=_parse_feature_dict(raw.get("input_features")),
            output_features=_parse_feature_dict(raw.get("output_features")),
        )
        cfg.pretrained_path = Path(path_str) if Path(path_str).exists() else path_str
        return cfg


# ---------------------------------------------------------------------------
# Standard LeRobot Batch -> Megakernel Input Extractors (Zero-UMD)
# ---------------------------------------------------------------------------


def _to_uint8_hwc(img: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """Convert any LeRobot/sim image tensor or array to contiguous uint8 ``[H, W, 3]`` RGB."""
    if isinstance(img, torch.Tensor):
        t = img.detach().cpu()
    else:
        t = torch.from_numpy(np.ascontiguousarray(img))

    # Strip leading batch / temporal dims ([B, T, C, H, W] or [B, C, H, W] or [B, H, W, C])
    while t.ndim > 3:
        t = t[0] if t.ndim == 4 else t[0, -1]

    if t.ndim != 3:
        raise ValueError(f"Expected 3D image after squeezing batch, got shape {tuple(t.shape)}")

    # CHW -> HWC
    if t.shape[0] in (1, 3) and t.shape[-1] not in (1, 3):
        t = t.permute(1, 2, 0)
    elif t.shape[0] == 3 and t.shape[-1] == 3:
        # 3x3 edge case: assume HWC
        pass
    elif t.shape[-1] not in (1, 3):
        raise ValueError(f"Expected RGB image with 3 channels, got shape {tuple(t.shape)}")

    if t.shape[-1] == 1:
        t = t.repeat(1, 1, 3)

    if t.dtype == torch.uint8:
        arr = t.contiguous().numpy()
    else:
        tf = t.float()
        if tf.numel() > 0:
            vmin = float(tf.min().item())
            vmax = float(tf.max().item())
            if vmin < -0.05 and vmax <= 1.05:
                # [-1, 1] -> [0, 255]
                tf = (tf + 1.0) * 127.5
            elif vmax <= 1.5:
                # [0, 1] -> [0, 255]
                tf = tf * 255.0
        arr = tf.round().clamp(0.0, 255.0).to(torch.uint8).contiguous().numpy()
    return np.ascontiguousarray(arr, dtype=np.uint8)


def extract_batch_images_u8(
    batch: Mapping[str, Any],
    *,
    num_cameras: int = 2,
    expected_keys: Optional[Sequence[str]] = None,
    camera_aliases: Tuple[Tuple[str, ...], ...] = (
        _DEFAULT_CAM0_ALIASES,
        _DEFAULT_CAM1_ALIASES,
        _DEFAULT_CAM2_ALIASES,
    ),
) -> List[np.ndarray]:
    """Extract ordered ``[cam0, cam1, ...]`` uint8 ``[H, W, 3]`` RGB frames from a LeRobot batch dict."""
    # Direct convenience keys (e.g. libero_demo / HTTP dict format)
    if "images" in batch:
        raw_imgs = batch["images"]
        if isinstance(raw_imgs, (list, tuple)) and len(raw_imgs) >= num_cameras:
            return [_to_uint8_hwc(raw_imgs[i]) for i in range(num_cameras)]
        if isinstance(raw_imgs, Mapping) and len(raw_imgs) >= num_cameras:
            # Map dict keys (e.g. {"exterior_image_1_left": ..., "wrist_image_left": ...} or {"cam_high": ...})
            prefixed = {
                (k if str(k).startswith("observation.images.") else f"observation.images.{k}"): v
                for k, v in raw_imgs.items()
            }
            return extract_batch_images_u8(
                prefixed,
                num_cameras=num_cameras,
                expected_keys=expected_keys,
                camera_aliases=camera_aliases,
            )
    if "agentview_rgb" in batch and "wrist_rgb" in batch and num_cameras == 2:
        return [_to_uint8_hwc(batch["agentview_rgb"]), _to_uint8_hwc(batch["wrist_rgb"])]

    # 1. Exact checkpoint expected visual feature keys (skipping empty_camera placeholders)
    selected_keys: List[str] = []
    if expected_keys:
        real_expected = [k for k in expected_keys if "empty_camera" not in k]
        if len(real_expected) >= num_cameras and all(k in batch for k in real_expected[:num_cameras]):
            selected_keys = list(real_expected[:num_cameras])

    # 2. Alias matching (handles camera1/camera2, image/wrist_image, front/wrist, image/image2 seamlessly!)
    if len(selected_keys) < num_cameras:
        selected_keys = []
        used = set()
        for slot_aliases in camera_aliases[:num_cameras]:
            for cand in slot_aliases:
                if cand in batch and cand not in used:
                    selected_keys.append(cand)
                    used.add(cand)
                    break

    # 3. Fallback: any remaining observation.images.* keys in deterministic sorted order
    if len(selected_keys) < num_cameras:
        used = set(selected_keys)
        for k in sorted(batch.keys()):
            if k in used or "empty_camera" in k:
                continue
            if k.startswith("observation.images.") or k == "observation.image":
                selected_keys.append(k)
                used.add(k)
                if len(selected_keys) >= num_cameras:
                    break

    if len(selected_keys) < num_cameras:
        raise KeyError(
            f"Could not extract {num_cameras} camera image(s) from observation batch "
            f"(available keys: {sorted(batch.keys())}, matched: {selected_keys})"
        )

    return [_to_uint8_hwc(batch[k]) for k in selected_keys[:num_cameras]]


def extract_batch_state(batch: Mapping[str, Any], *, default_dim: int = 8) -> np.ndarray:
    """Extract 1D float32 robot state vector from a LeRobot observation batch."""
    raw = batch.get("observation.state")
    if raw is None:
        raw = batch.get("state")
    if raw is None or isinstance(raw, Mapping):
        return np.zeros((default_dim,), dtype=np.float32)
    if isinstance(raw, torch.Tensor):
        t = raw.detach().float().cpu()
        while t.ndim > 1:
            t = t[0] if t.ndim == 2 else t[0, -1]
        return np.ascontiguousarray(t.numpy(), dtype=np.float32)
    arr = np.asarray(raw, dtype=np.float32)
    while arr.ndim > 1:
        arr = arr[0] if arr.ndim == 2 else arr[0, -1]
    return np.ascontiguousarray(arr, dtype=np.float32)


def _flat_state_to_groot_droid_state(state_f32: np.ndarray) -> Dict[str, np.ndarray]:
    """Convert a flat 1D state vector to GR00T-N1.7 DROID state groups with valid unit-norm rot6d."""
    st17 = np.zeros((17,), dtype=np.float32)
    flat = np.asarray(state_f32, dtype=np.float32).reshape(-1)
    if flat.size > 0:
        n_cp = min(17, int(flat.size))
        st17[:n_cp] = flat[:n_cp]
    eef_9d = st17[0:9].copy()
    if float(np.linalg.norm(eef_9d[3:6])) < 1e-6 or float(np.linalg.norm(eef_9d[6:9])) < 1e-6:
        eef_9d[3:9] = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    return {
        "eef_9d": eef_9d,
        "gripper_position": st17[9:10].copy(),
        "joint_position": st17[10:17].copy(),
    }


def _extract_groot_state_dict(batch: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    raw = batch.get("state")
    if isinstance(raw, Mapping) and all(k in raw for k in ("eef_9d", "gripper_position", "joint_position")):
        return raw
    return None


def extract_batch_instruction(batch: Mapping[str, Any], *, default: str = "") -> str:
    """Extract natural-language task string from a LeRobot observation batch."""
    val = batch.get("task")
    if val is None:
        val = batch.get("instruction")
    if val is None:
        val = batch.get("prompt")
    if val is None:
        return default
    if isinstance(val, (list, tuple)):
        return str(val[0]) if val else default
    return str(val)


# ---------------------------------------------------------------------------
# Universal Megakernel Policy Wrapper (ALL 22 MEGAKERNEL_CATALOG models)
# ---------------------------------------------------------------------------


class TTUniversalMegakernelPolicy(PreTrainedPolicy):
    """Unified LeRobot ``PreTrainedPolicy`` wrapping ANY of the 22 modular persistent Blackhole megakernels.

    Exposes standard LeRobot serving & evaluation methods:
      - ``predict_action_chunk(batch, *, noise=None, **kwargs) -> torch.Tensor`` of shape ``[1, H, D]``
      - ``select_action(batch, *, noise=None, **kwargs) -> torch.Tensor`` of shape ``[1, D]``
      - ``reset()`` / ``drop_queued_actions()`` / ``close()``
      - ``config`` / ``info()`` / ``kernel_digest`` / ``last_timing_ms``

    Because it inherits directly from ``PreTrainedPolicy`` (``nn.Module``), it plugs straight into
    unmodified ``lerobot.scripts.lerobot_eval.eval_policy_all``, ``PolicyRunner`` (Zenoh), and
    ``lerobot.scripts.lerobot_rollout`` WITHOUT loading host PyTorch model weights!
    """

    name = "tt_megakernel"
    config_class = MegakernelPolicyConfig
    _action_queue_attrs = ("_action_queue",)

    def __init__(
        self,
        policy_type: str,
        weights_repo: Optional[Union[str, Path]] = None,
        *,
        config: Optional[PreTrainedConfig] = None,
        device: Any = None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        n_action_steps: Optional[int] = None,
        num_cameras: Optional[int] = None,
        num_steps: Optional[int] = None,
        warmup: bool = True,
        seed_base: int = 0,
        **megakernel_kwargs: Any,
    ) -> None:
        pt = str(policy_type).strip().lower()
        if pt not in MEGAKERNEL_POLICY_SPECS:
            raise ValueError(
                f"Unsupported megakernel policy_type={policy_type!r}; "
                f"expected one of {sorted(MEGAKERNEL_POLICY_SPECS.keys())}"
            )
        spec = MEGAKERNEL_POLICY_SPECS[pt]
        resolved_weights = str(weights_repo or spec.default_weights)

        if config is None:
            config = load_policy_config_safe(resolved_weights, policy_type_override=pt)
        config.device = "cpu"
        config.pretrained_path = Path(resolved_weights) if Path(resolved_weights).exists() else resolved_weights

        # Initialize PreTrainedPolicy (nn.Module)
        super().__init__(config)

        self.policy_type = pt
        self.spec = spec
        self.weights_repo = resolved_weights
        self._external_device: Any = None
        self._owns_external_device: bool = False
        self._closed: bool = False
        self._action_queue: deque[torch.Tensor] = deque()
        self._groot_prev_frames: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._seed_base: int = int(seed_base)
        self._call_counter: int = 0
        self.last_timing_ms: Dict[str, float] = {}
        self.output_space: str = "physical"  # megakernels return unnormalized physical env actions

        # Instantiate the exact Blackhole megakernel class lazily (ttnn imported only here!)
        self.mk = self._build_megakernel(
            spec,
            resolved_weights,
            device=device,
            device_id=device_id,
            dispatch=dispatch,
            num_cameras=num_cameras,
            num_steps=num_steps,
            warmup=warmup,
            megakernel_kwargs=megakernel_kwargs,
        )

        # Synchronize authoritative chunk_size, n_action_steps, action_dim, num_cameras from live megakernel
        self.chunk_size: int = self._infer_chunk_size()
        self.action_dim: int = self._infer_action_dim()
        self.num_cameras: int = int(num_cameras or self._infer_num_cameras())
        cfg_n_act = getattr(config, "n_action_steps", None)
        if n_action_steps is not None:
            self.n_action_steps = int(n_action_steps)
        elif isinstance(cfg_n_act, int) and 0 < cfg_n_act <= self.chunk_size:
            self.n_action_steps = int(cfg_n_act)
        else:
            self.n_action_steps = min(int(spec.default_n_action_steps), self.chunk_size)

        # Keep config output_features['action'] aligned with actual megakernel physical output dim (e.g. 7D for Cosmos3)
        if getattr(self.config, "output_features", None) is not None and "action" in self.config.output_features:
            cur_act = self.config.output_features["action"]
            if tuple(cur_act.shape) != (self.action_dim,):
                self.config.output_features["action"] = PolicyFeature(
                    type=FeatureType.ACTION,
                    shape=(self.action_dim,),
                )
        elif getattr(self.config, "output_features", None) is None:
            self.config.output_features = {
                "action": PolicyFeature(type=FeatureType.ACTION, shape=(self.action_dim,))
            }

        self._expected_image_keys: Tuple[str, ...] = tuple(
            k
            for k, v in (getattr(self.config, "input_features", None) or {}).items()
            if getattr(v, "type", None) == FeatureType.VISUAL and "empty_camera" not in k
        )
        self.eval()

    @classmethod
    def from_pretrained(  # type: ignore[override]
        cls,
        policy_type: str,
        weights_repo: Optional[Union[str, Path]] = None,
        **kwargs: Any,
    ) -> "TTUniversalMegakernelPolicy":
        return cls(policy_type, weights_repo, **kwargs)

    def _build_megakernel(
        self,
        spec: MegakernelPolicySpec,
        weights_repo: str,
        *,
        device: Any,
        device_id: int,
        dispatch: Optional[str],
        num_cameras: Optional[int],
        num_steps: Optional[int],
        warmup: bool,
        megakernel_kwargs: Dict[str, Any],
    ) -> Any:
        mod = importlib.import_module(spec.module_path)
        mk_cls = getattr(mod, spec.class_name)
        kw = dict(megakernel_kwargs)
        pt = spec.policy_type

        if spec.loader_kind == "from_pretrained":
            if pt == "xvla":
                if device is not None:
                    from tt_lerobot.megakernel.xvla.weights import load_xvla_weights

                    call_kw: Dict[str, Any] = {
                        "dispatch": dispatch,
                        "warmup": bool(warmup),
                    }
                    if num_cameras is not None:
                        call_kw["num_cameras"] = int(num_cameras)
                    if num_steps is not None:
                        call_kw["num_steps"] = int(num_steps)
                    call_kw.update(kw)
                    return mk_cls(device, load_xvla_weights(weights_repo), **call_kw)
                call_kw = {
                    "device_id": int(device_id),
                    "dispatch": dispatch,
                    "warmup": bool(warmup),
                }
                if num_steps is not None:
                    call_kw["num_steps"] = int(num_steps)
                call_kw.update(kw)
                return mk_cls.from_pretrained(weights_repo, **call_kw)

            if pt == "groot":
                call_kw = {
                    "device": device,
                    "device_id": int(device_id),
                    "dispatch": dispatch,
                    "capture_trace": bool(warmup),
                }
                if num_steps is not None:
                    call_kw["num_steps"] = int(num_steps)
                call_kw.update(kw)
                return mk_cls.from_pretrained(weights_repo, **call_kw)

            call_kw = {
                "device": device,
                "device_id": int(device_id),
                "dispatch": dispatch,
            }
            if spec.has_warmup_kwarg:
                call_kw["warmup"] = bool(warmup)
            if num_cameras is not None and pt in (
                "smolvla",
                "dm05",
                "g05",
                "vla_jepa",
                "fineart_vla",
                "nat_vla",
                "lingbot_vla_v2",
            ):
                call_kw["num_cameras"] = int(num_cameras)
            if num_steps is not None and pt != "nat_vla":
                if pt == "lingbot_va":
                    call_kw["num_action_steps"] = int(num_steps)
                else:
                    call_kw["num_steps"] = int(num_steps)
            call_kw.update(kw)
            inst = mk_cls.from_pretrained(weights_repo, **call_kw)
            if warmup and not spec.has_warmup_kwarg and hasattr(inst, "warmup"):
                inst.warmup()
            return inst

        if spec.loader_kind == "kwargs_init":
            # RDT2Megakernel(*, weights_dirs=..., device=..., device_id=..., dispatch=..., num_steps=...)
            call_kw = {
                "device": device,
                "device_id": int(device_id),
                "dispatch": dispatch,
            }
            if num_steps is not None:
                call_kw["num_steps"] = int(num_steps)
            call_kw.update(kw)
            inst = mk_cls(**call_kw)
            if warmup and hasattr(inst, "warmup"):
                inst.warmup()
            return inst

        if spec.loader_kind == "device_then_init":
            # PI0FastPolicyRunner(device, weights_repo, ...)
            from tt_lerobot.megakernel.common import open_megakernel_device

            if device is None:
                dev = open_megakernel_device(device_id=int(device_id), dispatch=dispatch)
                self._external_device = dev
                self._owns_external_device = True
            else:
                dev = device
                self._external_device = dev
                self._owns_external_device = False
            call_kw = {
                "num_cameras": int(num_cameras or spec.default_num_cameras),
                "dispatch": dispatch,
            }
            call_kw.update(kw)
            inst = mk_cls(dev, weights_repo, **call_kw)
            if warmup and hasattr(inst, "warmup"):
                inst.warmup()
            return inst

        # spec.loader_kind == "init"
        call_kw = {
            "device": device,
            "device_id": int(device_id),
            "dispatch": dispatch,
        }
        if num_cameras is not None and pt in ("pi0", "evo1", "molmoact2"):
            call_kw["num_cameras"] = int(num_cameras)
        if num_steps is not None:
            if pt in ("lawam", "fastwam"):
                call_kw["default_num_steps"] = int(num_steps)
            else:
                call_kw["num_steps"] = int(num_steps)
        call_kw.update(kw)
        inst = mk_cls(weights_repo, **call_kw)
        if warmup:
            if hasattr(inst, "warmup"):
                inst.warmup()
            elif pt == "lawam":
                z = np.zeros((256, 256, 3), dtype=np.uint8)
                inst.predict_chunk(z, z, "warmup", seed=0)
            elif pt == "fastwam":
                z = np.zeros((224, 224, 3), dtype=np.uint8)
                inst.predict_chunk(z, z, np.zeros((8,), dtype=np.float32), "warmup", seed=0)
        return inst

    def _infer_chunk_size(self) -> int:
        pt = self.policy_type
        if pt == "lawam":
            return 8
        if pt == "lingbot_va":
            return 16
        if pt == "longwam":
            return 80
        if pt == "fastwam":
            return 32
        if pt == "pi0_fast":
            return int(getattr(self.mk, "action_horizon", self.spec.default_chunk_size))
        for attr in ("chunk_size", "horizon"):
            v = getattr(self.mk, attr, None)
            if isinstance(v, int) and v > 0:
                return v
        return int(self.spec.default_chunk_size)

    def _infer_action_dim(self) -> int:
        pt = self.policy_type
        if pt in ("cosmos3_edge", "cosmos3_nano", "lawam", "lingbot_va", "fastwam", "longwam", "g05", "xvla", "vla_jepa"):
            return 7
        if pt == "groot":
            return 17
        if pt == "rdt2":
            return 20
        if pt == "wall_oss_05":
            return 26
        if pt in ("pi0", "fineart_vla"):
            pp = getattr(self.mk, "preprocessor", None)
            if pp is not None and hasattr(pp, "action_dim"):
                return int(pp.action_dim)
            return int(self.spec.default_action_dim)
        for attr in ("action_dim", "env_action_dim", "raw_action_dim"):
            v = getattr(self.mk, attr, None)
            if isinstance(v, int) and v > 0:
                return v
        return int(self.spec.default_action_dim)

    def _infer_num_cameras(self) -> int:
        for attr in ("num_cameras", "cameras"):
            v = getattr(self.mk, attr, None)
            if isinstance(v, int) and v > 0:
                return v
        return int(self.spec.default_num_cameras)

    @property
    def _tt_inference_engine(self) -> "TTUniversalMegakernelPolicy":
        return self

    @property
    def kernel_digest(self) -> str:
        if hasattr(self.mk, "kernel_digest"):
            return str(self.mk.kernel_digest)
        inner = getattr(self.mk, "megakernel", None)
        if inner is not None and hasattr(inner, "kernel_digest"):
            return str(inner.kernel_digest)
        return MEGAKERNEL_CATALOG[self.policy_type].kernel_digest

    def info(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "policy_type": self.policy_type,
            "weights_repo": self.weights_repo,
            "kernel_digest": self.kernel_digest,
            "chunk_size": self.chunk_size,
            "n_action_steps": self.n_action_steps,
            "action_dim": self.action_dim,
            "num_cameras": self.num_cameras,
            "stages": list(MEGAKERNEL_CATALOG[self.policy_type].stages),
        }
        if hasattr(self.mk, "info") and callable(self.mk.info):
            out.update(self.mk.info())
        elif hasattr(self.mk, "metadata") and callable(self.mk.metadata):
            out.update(self.mk.metadata())
        return out

    # -- PreTrainedPolicy serving contracts (Zenoh PolicyRunner + lerobot-eval) --
    def chunk_inference_spec(self):
        from lerobot.inference import ChunkPolicySpec, ExecutionMode

        return ChunkPolicySpec(
            prediction_steps=int(self.chunk_size),
            execution_steps=int(min(self.n_action_steps, self.chunk_size)),
            modes=(ExecutionMode.CHUNK,),
            training_max_delay=0,
            current_observation_only=True,
            retains_session_state=bool(self.spec.is_streaming),
        )

    def validate_chunk_input_features(self, features) -> None:
        rgb_feats = [f for f in features if getattr(f, "kind", None) == "rgb"]
        if len(rgb_feats) < self.num_cameras:
            raise ValueError(
                f"Megakernel policy {self.policy_type!r} requires at least {self.num_cameras} RGB camera features, "
                f"got {len(rgb_feats)}."
            )

    def get_optim_params(self) -> dict:
        return {}

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict | None]:
        raise NotImplementedError("TTUniversalMegakernelPolicy is an inference-only Blackhole megakernel policy.")

    def reset(self) -> None:
        self._action_queue.clear()
        self._groot_prev_frames = None
        self._call_counter = 0
        if hasattr(self.mk, "reset") and callable(self.mk.reset):
            self.mk.reset()

    def _next_seed(self, explicit_seed: Optional[int]) -> Optional[int]:
        if explicit_seed is not None:
            return int(explicit_seed)
        if self.policy_type == "longwam":
            # Matches longwam/eval_libero_and_publish.py (hits fixed-seed noise cache on device!)
            return 1
        s = self._seed_base + self._call_counter
        self._call_counter += 1
        return s

    def _predict_chunk_np(
        self,
        images_u8: List[np.ndarray],
        instruction: str,
        state_f32: np.ndarray,
        *,
        noise: Optional[torch.Tensor] = None,
        seed: Optional[int] = None,
        prompt_bucket: Optional[int] = None,
        num_steps: Optional[int] = None,
        already_observed: bool = False,
        pad_to_chunk_size: bool = False,
        raw_state_dict: Optional[Mapping[str, Any]] = None,
    ) -> np.ndarray:
        if self._closed:
            raise RuntimeError(f"TTUniversalMegakernelPolicy({self.policy_type!r}) is closed")

        pt = self.policy_type
        req_seed = self._next_seed(seed)
        t0 = time.perf_counter()

        if pt == "smolvla":
            if num_steps is not None and int(num_steps) != self.mk.num_steps:
                self.mk.reconfigure_runtime_steps(int(num_steps))
            pred = self.mk.predict(
                images_u8, instruction, state_f32, seed=req_seed, noise=noise, prompt_bucket=prompt_bucket
            )
            acts = np.asarray(pred.actions, dtype=np.float32)
            self.last_timing_ms = {
                "device_ms": float(pred.device_ms),
                "upload_ms": float(pred.upload_ms),
                "preprocess_ms": float(pred.preprocess_ms),
                "total_ms": float(pred.total_ms),
            }
            return acts

        if pt == "pi0":
            acts, lat_ms, _ = self.mk.predict(
                images_u8,
                instruction,
                state_f32,
                seed=req_seed,
                num_steps=num_steps,
                prompt_bucket=prompt_bucket,
            )
            self.last_timing_ms = {
                "device_ms": float(lat_ms),
                "total_ms": (time.perf_counter() - t0) * 1e3,
            }
            return np.asarray(acts, dtype=np.float32)

        if pt == "pi0_fast":
            acts, info = self.mk.predict_libero_chunk_with_info(
                {
                    "agentview_rgb": images_u8[0],
                    "wrist_rgb": images_u8[1],
                    "state": state_f32,
                    "instruction": instruction,
                },
                prompt_bucket=prompt_bucket,
            )
            self.last_timing_ms = {
                "device_ms": float(info.get("device_ms", 0.0)),
                "prefill_ms": float(info.get("prefill_ms", 0.0)),
                "decode_ms": float(info.get("decode_ms", 0.0)),
                "total_ms": float(info.get("e2e_ms", (time.perf_counter() - t0) * 1e3)),
            }
            return np.asarray(acts, dtype=np.float32)

        if pt == "lawam":
            res = self.mk.predict_chunk(
                images_u8[0],
                images_u8[1],
                instruction,
                num_steps=num_steps,
                prompt_bucket=prompt_bucket,
                seed=req_seed,
                noise=noise,
                postprocess=True,
            )
            self.last_timing_ms = {
                "device_ms": float(res["device_ms"]),
                "total_ms": float(res["e2e_ms"]),
            }
            return np.asarray(res["actions"], dtype=np.float32)

        if pt == "evo1":
            acts, lat_ms, _ = self.mk.predict(
                images_u8,
                instruction,
                state_f32,
                seed=req_seed,
                noise=noise,
                num_steps=num_steps,
                prompt_bucket=prompt_bucket,
                binarize_gripper=True,
            )
            self.last_timing_ms = {
                "device_ms": float(lat_ms),
                "total_ms": (time.perf_counter() - t0) * 1e3,
            }
            return np.asarray(acts, dtype=np.float32)

        if pt == "dm05":
            if num_steps is not None and int(num_steps) != self.mk.num_steps:
                self.mk.reconfigure_runtime_steps(int(num_steps))
            pred = self.mk.predict(
                images_u8, instruction, state_f32, seed=req_seed, noise=noise, prompt_bucket=prompt_bucket
            )
            self.last_timing_ms = {
                "device_ms": float(pred.device_ms),
                "upload_ms": float(pred.upload_ms),
                "preprocess_ms": float(pred.preprocess_ms),
                "total_ms": float(pred.total_ms),
            }
            return np.asarray(pred.actions, dtype=np.float32)

        if pt == "g05":
            if num_steps is not None and int(num_steps) != self.mk.num_steps:
                self.mk.reconfigure_runtime_steps(int(num_steps))
            pred = self.mk.predict(
                images_u8, instruction, state_f32, seed=req_seed, noise=noise, prompt_bucket=prompt_bucket
            )
            self.last_timing_ms = {
                "device_ms": float(pred.device_ms),
                "upload_ms": float(pred.upload_ms),
                "preprocess_ms": float(pred.preprocess_ms),
                "total_ms": float(pred.total_ms),
            }
            return np.asarray(pred.actions, dtype=np.float32)

        if pt == "molmoact2":
            acts, lat_ms, _ = self.mk.predict(
                images_u8,
                instruction,
                state_f32,
                seed=req_seed,
                noise=noise,
                num_steps=num_steps,
                prompt_bucket=prompt_bucket,
            )
            self.last_timing_ms = {
                "device_ms": float(lat_ms),
                "total_ms": (time.perf_counter() - t0) * 1e3,
            }
            return np.asarray(acts, dtype=np.float32)

        if pt == "lingbot_va":
            if num_steps is not None and int(num_steps) != self.mk.num_action_steps:
                self.mk.reconfigure_runtime(num_action_steps=int(num_steps))
            pred = self.mk.predict_chunk(
                images=images_u8,
                instruction=instruction,
                seed=req_seed,
                action_noise=noise,
                return_video=False,
            )
            acts = np.asarray(pred.actions, dtype=np.float32)
            if pad_to_chunk_size and acts.shape[0] < self.chunk_size:
                pad_n = self.chunk_size - acts.shape[0]
                acts = np.concatenate([acts, np.repeat(acts[-1:, :], pad_n, axis=0)], axis=0)
            self.last_timing_ms = {
                "device_ms": float(pred.device_ms),
                "vae_ms": float(pred.vae_ms),
                "total_ms": float(pred.total_ms),
            }
            return acts

        if pt in ("cosmos3_edge", "cosmos3_nano"):
            pred = self.mk.predict(
                images_u8,
                instruction,
                state_f32,
                seed=req_seed,
                action_noise=noise,
                prompt_bucket=prompt_bucket,
                num_steps=num_steps,
                reuse_prompt_kv=True,
                return_video=False,
            )
            self.last_timing_ms = {
                "device_ms": float(pred.device_ms),
                "upload_ms": float(pred.upload_ms),
                "preprocess_ms": float(pred.preprocess_ms),
                "total_ms": float(pred.total_ms),
            }
            return np.asarray(pred.actions, dtype=np.float32)

        if pt == "fastwam":
            res = self.mk.predict_chunk(
                images_u8[0],
                images_u8[1],
                state_f32,
                instruction,
                num_steps=num_steps,
                seed=req_seed,
                noise=noise,
                postprocess=True,
            )
            self.last_timing_ms = {
                "device_ms": float(res["device_ms"]),
                "preprocess_ms": float(res["preprocess_ms"]),
                "text_ms": float(res["text_ms"]),
                "total_ms": float(res["e2e_ms"]),
            }
            return np.asarray(res["actions"], dtype=np.float32)

        if pt == "longwam":
            if num_steps is not None and int(num_steps) != self.mk.runtime.num_steps:
                self.mk.reconfigure_runtime(num_steps=int(num_steps))
            pred = self.mk.predict(
                images_u8,
                instruction,
                state_f32,
                seed=req_seed,
                step_stride=self.n_action_steps,
                already_observed=already_observed,
                action_noise=noise,
            )
            self.last_timing_ms = {
                "device_ms": float(pred.device_ms),
                "upload_ms": float(pred.upload_ms),
                "preprocess_ms": float(pred.preprocess_ms),
                "total_ms": float(pred.total_ms),
            }
            return np.asarray(pred.actions, dtype=np.float32)

        if pt == "xvla":
            pred = self.mk.predict(
                images_u8,
                instruction,
                state_f32,
                seed=req_seed,
                noise=noise,
                prompt_bucket=prompt_bucket,
                num_steps=num_steps,
            )
            self.last_timing_ms = {
                "device_ms": float(pred.device_ms),
                "upload_ms": float(pred.upload_ms),
                "preprocess_ms": float(pred.preprocess_ms),
                "postprocess_ms": float(pred.postprocess_ms),
                "total_ms": float(pred.total_ms),
            }
            return np.asarray(pred.actions_7d, dtype=np.float32)

        if pt == "vla_jepa":
            pred = self.mk.predict(
                images_u8,
                instruction,
                state_f32,
                seed=req_seed,
                noise=noise,
                prompt_bucket=prompt_bucket,
                num_steps=num_steps,
            )
            self.last_timing_ms = {
                "device_ms": float(pred.device_ms),
                "upload_ms": float(pred.upload_ms),
                "preprocess_ms": float(pred.preprocess_ms),
                "readback_post_ms": float(pred.readback_post_ms),
                "total_ms": float(pred.total_ms),
            }
            return np.asarray(pred.actions, dtype=np.float32)

        if pt == "groot":
            c0_cur, c1_cur = images_u8[0], images_u8[1]
            if self._groot_prev_frames is None:
                c0_prev, c1_prev = c0_cur, c1_cur
            else:
                c0_prev, c1_prev = self._groot_prev_frames
            self._groot_prev_frames = (c0_cur, c1_cur)
            droid_imgs = {
                "exterior_image_1_left": np.stack([c0_prev, c0_cur], axis=0),
                "wrist_image_left": np.stack([c1_prev, c1_cur], axis=0),
            }
            droid_state = (
                raw_state_dict
                if raw_state_dict is not None
                else _flat_state_to_groot_droid_state(state_f32)
            )
            pred = self.mk.predict(
                droid_imgs,
                droid_state,
                instruction,
                noise=noise,
                seed=req_seed,
                num_steps=num_steps,
            )
            acts = np.concatenate(
                [
                    np.asarray(pred.actions[k][0], dtype=np.float32)
                    for k in ("eef_9d", "gripper_position", "joint_position")
                ],
                axis=-1,
            )
            self.last_timing_ms = {
                "device_ms": float(pred.device_ms),
                "upload_ms": float(pred.upload_ms),
                "preprocess_ms": float(pred.preprocess_ms),
                "readback_post_ms": float(pred.readback_post_ms),
                "total_ms": float(pred.total_ms),
            }
            return np.ascontiguousarray(acts, dtype=np.float32)

        if pt == "rdt2":
            st20 = np.zeros((20,), dtype=np.float32)
            if state_f32.size > 0:
                n_cp = min(20, int(state_f32.size))
                st20[:n_cp] = state_f32[:n_cp]
            acts, timing, _bkt, _ntok = self.mk.predict(
                images_u8,
                instruction,
                st20,
                seed=req_seed,
                noise=noise,
                num_steps=num_steps,
                prompt_bucket=prompt_bucket,
            )
            self.last_timing_ms = {
                "device_ms": float(timing.get("inference", 0.0)),
                "preprocess_ms": float(timing.get("preprocess", 0.0)),
                "total_ms": float(timing.get("total", (time.perf_counter() - t0) * 1e3)),
            }
            return np.asarray(acts, dtype=np.float32)

        if pt == "fineart_vla":
            acts, info = self.mk.predict_actions(
                images_u8,
                instruction,
                state_f32,
                noise=noise,
                seed=req_seed,
                num_steps=num_steps,
                prompt_bucket=prompt_bucket,
            )
            self.last_timing_ms = {
                "device_ms": float(info.get("device_ms", 0.0)),
                "total_ms": float(info.get("e2e_ms", info.get("total_ms", (time.perf_counter() - t0) * 1e3))),
            }
            return np.asarray(acts, dtype=np.float32)

        if pt == "nat_vla":
            pred = self.mk.predict(
                images_u8,
                instruction,
                state_f32,
                action_dim=self.action_dim,
                prompt_bucket=prompt_bucket,
            )
            self.last_timing_ms = {
                "device_ms": float(pred.device_ms),
                "detok_ms": float(pred.detok_ms),
                "upload_ms": float(pred.upload_ms),
                "preprocess_ms": float(pred.preprocess_ms),
                "total_ms": float(pred.total_ms),
            }
            return np.asarray(pred.actions, dtype=np.float32)

        if pt == "eo1":
            acts, timing, _bkt, _ntok = self.mk.predict(
                images_u8,
                instruction,
                state_f32,
                seed=req_seed,
                noise=noise,
                num_steps=num_steps,
                prompt_bucket=prompt_bucket,
                action_dim=self.action_dim,
            )
            self.last_timing_ms = {
                "device_ms": float(timing.get("inference", 0.0)),
                "preprocess_ms": float(timing.get("preprocess", 0.0)),
                "total_ms": float(timing.get("total", (time.perf_counter() - t0) * 1e3)),
            }
            return np.asarray(acts, dtype=np.float32)

        if pt == "wall_oss_05":
            acts, timing, _bkt, _ntok = self.mk.predict(
                images_u8,
                instruction,
                state_f32,
                seed=req_seed,
                noise=noise,
                num_steps=num_steps,
                prompt_bucket=prompt_bucket,
            )
            self.last_timing_ms = {
                "device_ms": float(timing.get("inference", 0.0)),
                "preprocess_ms": float(timing.get("preprocess", 0.0)),
                "total_ms": float(timing.get("total", (time.perf_counter() - t0) * 1e3)),
            }
            return np.asarray(acts, dtype=np.float32)

        if pt == "lingbot_vla_v2":
            pred = self.mk.predict(
                images_u8,
                instruction,
                state_f32,
                seed=req_seed,
                noise=noise,
                num_steps=num_steps,
                prompt_bucket=prompt_bucket,
            )
            self.last_timing_ms = {
                "device_ms": float(pred.device_ms),
                "upload_ms": float(pred.upload_ms),
                "preprocess_ms": float(pred.preprocess_ms),
                "readback_post_ms": float(pred.readback_post_ms),
                "total_ms": float(pred.total_ms),
            }
            return np.asarray(pred.actions, dtype=np.float32)

        raise ValueError(f"Unhandled megakernel policy_type: {pt!r}")

    @torch.no_grad()
    def predict_action_chunk(
        self,
        batch: dict[str, Any],
        *,
        noise: Optional[torch.Tensor] = None,
        seed: Optional[int] = None,
        prompt_bucket: Optional[int] = None,
        num_steps: Optional[int] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Predict an unnormalized action chunk ``[1, H, D]`` fp32 from a standard LeRobot observation dict."""
        del kwargs
        images_u8 = extract_batch_images_u8(
            batch,
            num_cameras=self.num_cameras,
            expected_keys=self._expected_image_keys,
            camera_aliases=self.spec.camera_aliases,
        )
        state_f32 = extract_batch_state(batch)
        instruction = extract_batch_instruction(batch)
        raw_state_dict = _extract_groot_state_dict(batch) if self.policy_type == "groot" else None
        acts_np = self._predict_chunk_np(
            images_u8,
            instruction,
            state_f32,
            noise=noise,
            seed=seed,
            prompt_bucket=prompt_bucket,
            num_steps=num_steps,
            pad_to_chunk_size=True,
            raw_state_dict=raw_state_dict,
        )
        return torch.from_numpy(np.ascontiguousarray(acts_np, dtype=np.float32)).unsqueeze(0)

    @torch.no_grad()
    def select_action(
        self,
        batch: dict[str, Any],
        *,
        noise: Optional[torch.Tensor] = None,
        seed: Optional[int] = None,
        prompt_bucket: Optional[int] = None,
        num_steps: Optional[int] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Select a single action ``[1, D]`` fp32 with clean chunk-queue & streaming history management."""
        del kwargs
        images_u8 = extract_batch_images_u8(
            batch,
            num_cameras=self.num_cameras,
            expected_keys=self._expected_image_keys,
            camera_aliases=self.spec.camera_aliases,
        )
        instruction = extract_batch_instruction(batch)

        # Streaming LingBot-VA: delegates every tick to LingBotVAMegakernel.select_action (records keyframes!)
        if self.policy_type == "lingbot_va":
            req_seed = self._next_seed(seed) if not self.mk._action_queue else None
            act, chunk_pred = self.mk.select_action(images_u8, instruction, seed=req_seed)
            if chunk_pred is not None:
                self.last_timing_ms = {
                    "device_ms": float(chunk_pred.device_ms),
                    "vae_ms": float(chunk_pred.vae_ms),
                    "total_ms": float(chunk_pred.total_ms),
                }
            return torch.from_numpy(np.ascontiguousarray(act[: self.action_dim], dtype=np.float32)).unsqueeze(0)

        # Streaming Long-WAM: observes every tick into 49-tick rolling history buffer
        if self.policy_type == "longwam":
            self.mk.observe(images_u8[0], images_u8[1])
            if not self._action_queue:
                state_f32 = extract_batch_state(batch)
                acts_np = self._predict_chunk_np(
                    images_u8,
                    instruction,
                    state_f32,
                    noise=noise,
                    seed=seed,
                    prompt_bucket=prompt_bucket,
                    num_steps=num_steps,
                    already_observed=True,
                )
                n_take = min(self.n_action_steps, int(acts_np.shape[0]))
                for k in range(n_take):
                    self._action_queue.append(
                        torch.from_numpy(np.ascontiguousarray(acts_np[k, : self.action_dim], dtype=np.float32)).unsqueeze(0)
                    )
            return self._action_queue.popleft()

        # Standard chunked policies
        if not self._action_queue:
            state_f32 = extract_batch_state(batch)
            raw_state_dict = _extract_groot_state_dict(batch) if self.policy_type == "groot" else None
            acts_np = self._predict_chunk_np(
                images_u8,
                instruction,
                state_f32,
                noise=noise,
                seed=seed,
                prompt_bucket=prompt_bucket,
                num_steps=num_steps,
                raw_state_dict=raw_state_dict,
            )
            n_take = min(self.n_action_steps, int(acts_np.shape[0]))
            for k in range(n_take):
                self._action_queue.append(
                    torch.from_numpy(np.ascontiguousarray(acts_np[k, : self.action_dim], dtype=np.float32)).unsqueeze(0)
                )
        return self._action_queue.popleft()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if hasattr(self.mk, "close"):
                self.mk.close()
        finally:
            if self._owns_external_device and self._external_device is not None:
                import ttnn

                try:
                    ttnn.close_device(self._external_device)
                finally:
                    self._external_device = None

    def __enter__(self) -> "TTUniversalMegakernelPolicy":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def make_identity_megakernel_processors(
    rename_map: Optional[Mapping[str, str]] = None,
) -> Tuple[Any, Any]:
    """Build LeRobot-compatible identity ``(preprocessor, postprocessor)`` for self-contained megakernel policies."""
    from lerobot.processor import PolicyProcessorPipeline, RenameObservationsProcessorStep
    from lerobot.processor.converters import (
        batch_to_transition,
        policy_action_to_transition,
        transition_to_batch,
        transition_to_policy_action,
    )

    pre_steps = [RenameObservationsProcessorStep(dict(rename_map))] if rename_map else []
    preprocessor = PolicyProcessorPipeline(
        steps=pre_steps,
        to_transition=batch_to_transition,
        to_output=transition_to_batch,
    )
    postprocessor = PolicyProcessorPipeline(
        steps=[],
        to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action,
    )
    return preprocessor, postprocessor


def load_megakernel_policy(
    policy_type: Optional[str],
    weights_repo: Optional[Union[str, Path]] = None,
    *,
    device: Any = None,
    device_id: int = 0,
    dispatch: Optional[str] = None,
    config: Optional[PreTrainedConfig] = None,
    n_action_steps: Optional[int] = None,
    num_cameras: Optional[int] = None,
    num_steps: Optional[int] = None,
    warmup: bool = True,
    **kwargs: Any,
) -> PreTrainedPolicy:
    """Load ANY of the 23 supported Blackhole megakernel policies with a single unified API.

    If ``policy_type`` is ``None``, automatically infers it from ``weights_repo/config.json``.
    For the 22 ``MEGAKERNEL_CATALOG`` models, returns a ``TTUniversalMegakernelPolicy``.
    For ``pi05``, loads ``PI05Policy`` and attaches ``TTPI05MegakernelAdapter``.
    """
    pt = policy_type
    if pt is None:
        if config is not None and getattr(config, "type", None):
            pt = str(config.type)
        elif weights_repo is not None:
            pt = peek_policy_type(weights_repo)
    if not pt:
        raise ValueError(f"Could not determine megakernel policy_type from {weights_repo!r}")
    pt = str(pt).strip().lower()

    if pt == "pi05":
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from .tt_pi05_adapter import attach_tt_pi05_megakernel

        repo = str(weights_repo or "lerobot/pi05_base")
        pol_cfg = config if config is not None else load_policy_config_safe(repo)
        pol_cfg.device = "cpu"
        if n_action_steps is not None and hasattr(pol_cfg, "n_action_steps"):
            pol_cfg.n_action_steps = int(n_action_steps)
        policy = PI05Policy.from_pretrained(repo, config=pol_cfg).to("cpu").eval()
        attach_tt_pi05_megakernel(policy, mesh_device=device, checkpoint_path=repo, **kwargs)
        return policy

    return TTUniversalMegakernelPolicy(
        pt,
        weights_repo,
        config=config,
        device=device,
        device_id=device_id,
        dispatch=dispatch,
        n_action_steps=n_action_steps,
        num_cameras=num_cameras,
        num_steps=num_steps,
        warmup=warmup,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Direct In-Place Adapters for Unmodified LeRobot SmolVLAPolicy & PI0Policy
# (used by attach_tt_inference(policy, engine="megakernel"))
# ---------------------------------------------------------------------------


def _fold_smolvla_weights_from_policy(pt_policy: Any, repo_label: str = "<in-memory>") -> Any:
    """Fold weights directly from an in-memory ``SmolVLAPolicy`` state dict (supports LoRA-merged / fine-tuned models)."""
    from tt_lerobot.megakernel.smolvla import config as SC
    from tt_lerobot.megakernel.smolvla.weights import (
        ExpertLayerWeights,
        SigLIPLayerWeights,
        SmolVLAFoldedWeights,
        VLMLayerWeights,
        pad_k_n,
        pad_vec,
    )

    sd = {k: v.detach().cpu() for k, v in pt_policy.state_dict().items()}

    def _find(key: str) -> torch.Tensor:
        if key in sd:
            return sd[key]
        if key.startswith("model.") and key[6:] in sd:
            return sd[key[6:]]
        raise KeyError(key)

    def get_f32(k: str) -> torch.Tensor:
        return _find(k).to(torch.float32).clone()

    def get_bf16(k: str) -> torch.Tensor:
        return _find(k).to(torch.bfloat16).clone()

    q_scale = 1.0 / math.sqrt(64.0)
    vp = "model.vlm_with_expert.vlm.model.vision_model"
    w_patch = get_f32(f"{vp}.embeddings.patch_embedding.weight").reshape(768, 768).t().contiguous()
    b_patch = get_f32(f"{vp}.embeddings.patch_embedding.bias")
    pos_emb = get_f32(f"{vp}.embeddings.position_embedding.weight")
    pos_plus_b_patch = (pos_emb + b_patch[None, :]).contiguous()

    siglip_layers: List[SigLIPLayerWeights] = []
    for l in range(SC.S_L):
        lp = f"{vp}.encoder.layers.{l}"
        g1 = get_f32(f"{lp}.layer_norm1.weight")
        b1 = get_f32(f"{lp}.layer_norm1.bias")
        wq = get_f32(f"{lp}.self_attn.q_proj.weight").t() * q_scale
        bq = get_f32(f"{lp}.self_attn.q_proj.bias") * q_scale
        wk = get_f32(f"{lp}.self_attn.k_proj.weight").t()
        bk = get_f32(f"{lp}.self_attn.k_proj.bias")
        wv = get_f32(f"{lp}.self_attn.v_proj.weight").t()
        bv = get_f32(f"{lp}.self_attn.v_proj.bias")
        w_qkv_raw = torch.cat([wq, wk, wv], dim=1)
        b_qkv_raw = torch.cat([bq, bk, bv], dim=0)
        w_qkv = (w_qkv_raw * g1[:, None]).contiguous()
        b_qkv = (b_qkv_raw + b1 @ w_qkv_raw).contiguous()
        w_o = get_f32(f"{lp}.self_attn.out_proj.weight").t().contiguous()
        b_o = get_f32(f"{lp}.self_attn.out_proj.bias")
        g2 = get_f32(f"{lp}.layer_norm2.weight")
        b2 = get_f32(f"{lp}.layer_norm2.bias")
        w_fc1_raw = get_f32(f"{lp}.mlp.fc1.weight").t()
        b_fc1_raw = get_f32(f"{lp}.mlp.fc1.bias")
        w_fc1 = (w_fc1_raw * g2[:, None]).contiguous()
        b_fc1 = (b_fc1_raw + b2 @ w_fc1_raw).contiguous()
        w_fc2 = get_f32(f"{lp}.mlp.fc2.weight").t().contiguous()
        b_fc2 = get_f32(f"{lp}.mlp.fc2.bias")
        siglip_layers.append(SigLIPLayerWeights(w_qkv, b_qkv, w_o, b_o, w_fc1, b_fc1, w_fc2, b_fc2))

    g_post = get_f32(f"{vp}.post_layernorm.weight")
    b_post = get_f32(f"{vp}.post_layernorm.bias")
    g_post16 = g_post.repeat(SC.SCALE_FACTOR * SC.SCALE_FACTOR)
    b_post16 = b_post.repeat(SC.SCALE_FACTOR * SC.SCALE_FACTOR)
    w_conn_raw = get_f32("model.vlm_with_expert.vlm.model.connector.modality_projection.proj.weight").t()
    w_conn = (w_conn_raw * g_post16[:, None] * SC.V_EMB_SCALE).contiguous()
    b_conn = ((b_post16 @ w_conn_raw) * SC.V_EMB_SCALE).contiguous()

    tp = "model.vlm_with_expert.vlm.model.text_model"
    ep = "model.vlm_with_expert.lm_expert"
    embed_tokens = get_bf16(f"{tp}.embed_tokens.weight")
    w_st = get_f32("model.state_proj.weight").t()
    b_st = get_f32("model.state_proj.bias")
    w_state_2t = torch.zeros(64, SC.V_HIDDEN, dtype=torch.float32)
    w_state_2t[:32, :] = w_st
    w_state_2t[32, :] = b_st

    vlm_layers: List[VLMLayerWeights] = []
    for l in range(SC.V_L):
        lp = f"{tp}.layers.{l}"
        g1 = get_f32(f"{lp}.input_layernorm.weight")
        wq = get_f32(f"{lp}.self_attn.q_proj.weight").t() * q_scale
        wk = get_f32(f"{lp}.self_attn.k_proj.weight").t()
        wv = get_f32(f"{lp}.self_attn.v_proj.weight").t()
        w_qkv = (torch.cat([wq, wk, wv], dim=1) * g1[:, None]).contiguous()
        w_o = get_f32(f"{lp}.self_attn.o_proj.weight").t().contiguous()
        g2 = get_f32(f"{lp}.post_attention_layernorm.weight")
        w_up = get_f32(f"{lp}.mlp.up_proj.weight").t() * g2[:, None]
        w_gate = get_f32(f"{lp}.mlp.gate_proj.weight").t() * g2[:, None]
        w_gu = torch.cat([w_up, w_gate], dim=1).contiguous()
        w_down = get_f32(f"{lp}.mlp.down_proj.weight").t().contiguous()
        w_ck = w_cv = None
        if l % 2 == 1:
            w_ck = get_f32(f"{ep}.layers.{l}.self_attn.k_proj.weight").t().contiguous()
            w_cv = get_f32(f"{ep}.layers.{l}.self_attn.v_proj.weight").t().contiguous()
        vlm_layers.append(VLMLayerWeights(w_qkv, w_o, w_gu, w_down, w_ck, w_cv))

    w_in = get_f32("model.action_in_proj.weight")
    b_in = get_f32("model.action_in_proj.bias")
    w_at_in = get_f32("model.action_time_mlp_in.weight")
    b_at_in = get_f32("model.action_time_mlp_in.bias")
    w_a = w_at_in[:, : SC.E_HIDDEN_RAW]
    w_t = w_at_in[:, SC.E_HIDDEN_RAW :]
    w_fused_in = pad_k_n((w_a @ w_in).t().contiguous(), 32, SC.E_HIDDEN_PAD)
    b_in_base = (b_in @ w_a.t() + b_at_in).contiguous()
    w_time_t = w_t.t().contiguous()
    w_mlp_out = pad_k_n(get_f32("model.action_time_mlp_out.weight").t(), SC.E_HIDDEN_PAD, SC.E_HIDDEN_PAD)
    b_mlp_out = pad_vec(get_f32("model.action_time_mlp_out.bias"), SC.E_HIDDEN_PAD)

    expert_layers: List[ExpertLayerWeights] = []
    for l in range(SC.E_L):
        lp = f"{ep}.layers.{l}"
        is_cross = (l % 2 == 1)
        g1 = pad_vec(get_f32(f"{lp}.input_layernorm.weight"), SC.E_HIDDEN_PAD)
        wq = pad_k_n(get_f32(f"{lp}.self_attn.q_proj.weight").t() * q_scale, SC.E_HIDDEN_PAD, 960)
        if not is_cross:
            wk = pad_k_n(get_f32(f"{lp}.self_attn.k_proj.weight").t(), SC.E_HIDDEN_PAD, 320)
            wv = pad_k_n(get_f32(f"{lp}.self_attn.v_proj.weight").t(), SC.E_HIDDEN_PAD, 320)
            w_qkv = (torch.cat([wq, wk, wv], dim=1) * g1[:, None]).contiguous()
        else:
            w_qkv = (wq * g1[:, None]).contiguous()
        w_o = pad_k_n(get_f32(f"{lp}.self_attn.o_proj.weight").t(), 960, SC.E_HIDDEN_PAD)
        g2 = pad_vec(get_f32(f"{lp}.post_attention_layernorm.weight"), SC.E_HIDDEN_PAD)
        w_up = pad_k_n(get_f32(f"{lp}.mlp.up_proj.weight").t(), SC.E_HIDDEN_PAD, 2048) * g2[:, None]
        w_gate = pad_k_n(get_f32(f"{lp}.mlp.gate_proj.weight").t(), SC.E_HIDDEN_PAD, 2048) * g2[:, None]
        w_gu = torch.cat([w_up, w_gate], dim=1).contiguous()
        w_down = pad_k_n(get_f32(f"{lp}.mlp.down_proj.weight").t(), 2048, SC.E_HIDDEN_PAD)
        expert_layers.append(ExpertLayerWeights(is_cross, w_qkv, w_o, w_gu, w_down))

    g_final = pad_vec(get_f32(f"{ep}.norm.weight"), SC.E_HIDDEN_PAD)
    w_action_out_folded = (pad_k_n(get_f32("model.action_out_proj.weight").t(), SC.E_HIDDEN_PAD, 32) * g_final[:, None]).contiguous()
    b_action_out = get_f32("model.action_out_proj.bias")

    cfg = pt_policy.config
    img_feats = getattr(cfg, "image_features", None) or {}
    real_cams = sum(1 for k in img_feats if "empty_camera" not in k) or 2
    st_feat = getattr(cfg, "robot_state_feature", None)
    act_feat = getattr(cfg, "action_feature", None)
    return SmolVLAFoldedWeights(
        repo_id=repo_label,
        snapshot_dir=repo_label,
        config_json={},
        chunk_size=int(getattr(cfg, "chunk_size", 50)),
        n_action_steps=int(getattr(cfg, "n_action_steps", 10)),
        action_dim_raw=int(act_feat.shape[0]) if act_feat is not None else 7,
        state_dim_raw=int(st_feat.shape[0]) if st_feat is not None else 8,
        num_cameras=int(real_cams),
        w_patch=w_patch,
        pos_plus_b_patch=pos_plus_b_patch,
        siglip_layers=siglip_layers,
        w_conn=w_conn,
        b_conn=b_conn,
        embed_tokens=embed_tokens,
        w_state_2t=w_state_2t,
        vlm_layers=vlm_layers,
        w_fused_in=w_fused_in,
        b_in_base=b_in_base,
        w_time_t=w_time_t,
        w_mlp_out=w_mlp_out,
        b_mlp_out=b_mlp_out,
        expert_layers=expert_layers,
        w_action_out_folded=w_action_out_folded,
        b_action_out=b_action_out,
    )


class TTSmolVLAMegakernelAdapter:
    """Drop-in ``SmolVLAPolicy.model.sample_actions`` adapter running ``SmolVLAMegakernel`` (~11.5 ms on Blackhole).

    Preserves 100% of upstream ``SmolVLAPolicy`` (preprocessor, postprocessor, ``select_action`` queue,
    ``predict_action_chunk``, ``reset``, Zenoh ``PolicyRunner``, and ``lerobot-eval``).
    """

    supports_rtc_trained: bool = False

    def __init__(
        self,
        pt_policy: Any,
        *,
        weights_repo: Optional[Union[str, Path]] = None,
        device: Any = None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        fallback_engine: Any = None,
        **megakernel_kwargs: Any,
    ) -> None:
        from tt_lerobot.megakernel.common import open_megakernel_device
        from tt_lerobot.megakernel.smolvla.model import SmolVLAMegakernel
        from tt_lerobot.megakernel.smolvla.weights import load_smolvla_weights

        self.pt_policy = pt_policy
        self.fallback_engine = fallback_engine
        self.last_timing_ms: Dict[str, float] = {}
        self._closed: bool = False
        self._token_host_cache: Dict[Tuple[int, Tuple[int, ...], int, Tuple[bool, ...]], Dict[str, Any]] = {}

        cfg = pt_policy.config
        img_feats = getattr(cfg, "image_features", None) or {}
        real_cams = sum(1 for k in img_feats if "empty_camera" not in k)
        num_cameras = int(megakernel_kwargs.pop("num_cameras", real_cams or 2))
        num_steps = int(megakernel_kwargs.pop("num_steps", getattr(cfg, "num_steps", 10)))

        # Load folded weights from checkpoint dir/HF repo if available and not PEFT-wrapped, else fold from memory
        src_path = weights_repo or getattr(cfg, "pretrained_path", None)
        is_peft = type(pt_policy).__name__ == "PeftModel" or hasattr(pt_policy, "peft_config")
        if src_path is not None and not is_peft:
            weights = load_smolvla_weights(str(src_path))
        else:
            weights = _fold_smolvla_weights_from_policy(pt_policy, str(src_path or "<in-memory>"))

        own_dev = device is None
        if own_dev:
            device = open_megakernel_device(device_id=int(device_id), dispatch=dispatch)
        self.mk = SmolVLAMegakernel(
            device,
            weights,
            num_cameras=num_cameras,
            num_steps=num_steps,
            dispatch=dispatch,
            warmup=bool(megakernel_kwargs.pop("warmup", True)),
            **megakernel_kwargs,
        )
        self.mk._owns_device = own_dev
        self.kernel_digest = self.mk.kernel_digest

    def info(self) -> Dict[str, Any]:
        return self.mk.info()

    def _get_cached_token_host(
        self,
        bucket: int,
        ids: Tuple[int, ...],
        n_valid: int,
        cam_valid: Tuple[bool, ...],
    ) -> Dict[str, Any]:
        import ttnn
        from tt_lerobot.megakernel.smolvla import config as SC

        key = (bucket, ids, n_valid, cam_valid)
        cached = self._token_host_cache.get(key)
        if cached is not None:
            return cached
        pi = SC.build_prefix_inputs(
            num_cameras=self.mk.num_cameras,
            prompt_bucket=bucket,
            lang_tokens=ids,
            lang_valid_len=n_valid,
            state_norm=torch.zeros(SC.STATE_DIM, dtype=torch.float32),
            pad_token_id=self.mk.preprocessor.pad_token_id,
            camera_valid=cam_valid,
        )
        ei = SC.build_expert_inputs(
            action_row_bucket=self.mk.action_row_bucket,
            chunk_size=self.mk.chunk_size,
            n_valid_prefix=pi["n_valid_prefix"],
            noise=torch.zeros(self.mk.chunk_size, SC.ACTION_DIM, dtype=torch.float32),
        )
        entry = {
            "tokens": ttnn.from_torch(
                pi["tokens"].to(torch.int32).contiguous(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
            ),
            "mask_2d": ttnn.from_torch(pi["prefix_mask_2d"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "cos_p": ttnn.from_torch(pi["cos_prefix"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "sin_p": ttnn.from_torch(pi["sin_prefix"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "exp_pmask": ttnn.from_torch(
                pi["exp_prefix_mask"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
            ),
            "smask": ttnn.from_torch(ei["suffix_mask_2d"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "cos_ev": ttnn.from_torch(ei["cos_even"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "sin_ev": ttnn.from_torch(ei["sin_even"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "cos_od": ttnn.from_torch(ei["cos_odd"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "sin_od": ttnn.from_torch(ei["sin_odd"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "n_valid_prefix": pi["n_valid_prefix"],
        }
        self._token_host_cache[key] = entry
        return entry

    @staticmethod
    def _neg1_1_chw_to_im2col(img_chw: torch.Tensor) -> torch.Tensor:
        """Convert already-``[-1, 1]`` ``[3, H, W]`` tensor (from ``SmolVLAPolicy.prepare_images``) -> ``[1024, 768]``."""
        from tt_lerobot.megakernel.smolvla import config as SC

        t = img_chw.detach().cpu().float()
        if t.ndim == 3:
            t = t.unsqueeze(0)
        _, _, h, w = t.shape
        if h != SC.IMG_SIZE or w != SC.IMG_SIZE:
            ratio = max(w / SC.IMG_SIZE, h / SC.IMG_SIZE)
            rh = int(h / ratio)
            rw = int(w / ratio)
            t = F.interpolate(t, size=(rh, rw), mode="bilinear", align_corners=False)
            ph = max(0, SC.IMG_SIZE - rh)
            pw = max(0, SC.IMG_SIZE - rw)
            if ph > 0 or pw > 0:
                t = F.pad(t, (pw, 0, ph, 0), value=-1.0)
        return (
            t.unfold(2, SC.PATCH_SIZE, SC.PATCH_SIZE)
            .unfold(3, SC.PATCH_SIZE, SC.PATCH_SIZE)
            .permute(0, 2, 3, 1, 4, 5)
            .contiguous()
            .reshape(SC.PATCHES_PER_CAM, 3 * SC.PATCH_SIZE * SC.PATCH_SIZE)
        )

    @torch.no_grad()
    def sample_actions(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        noise=None,
        **kwargs,
    ) -> torch.Tensor:
        import ttnn
        from tt_lerobot.megakernel.common import TILE
        from tt_lerobot.megakernel.smolvla import config as SC

        if self._closed:
            raise RuntimeError("TTSmolVLAMegakernelAdapter is closed")

        m = self.pt_policy.model
        cfg = self.pt_policy.config
        if hasattr(m, "_rtc_enabled") and m._rtc_enabled():
            if self.fallback_engine is not None:
                return self.fallback_engine.sample_actions(
                    images, img_masks, lang_tokens, lang_masks, state, noise=noise, **kwargs
                )
            raise NotImplementedError(
                "TTSmolVLAMegakernelAdapter supports chunk-only execution; pass engine='ttml' or engine='auto' for RTC."
            )

        bsize = int(state.shape[0])
        device = state.device
        seq_s = int(cfg.chunk_size)
        max_action_dim = int(cfg.max_action_dim)

        if noise is None:
            noise_all = m.sample_noise((bsize, seq_s, max_action_dim), device).float()
        else:
            noise_all = noise.to(device=device, dtype=torch.float32)

        req_steps = int(kwargs.get("num_steps") or cfg.num_steps)
        if req_steps != self.mk.num_steps:
            self.mk.reconfigure_runtime_steps(req_steps)

        outputs: List[torch.Tensor] = []
        tot_dev_ms = 0.0
        tot_up_ms = 0.0
        tot_pre_ms = 0.0
        t_all0 = time.perf_counter()

        for b_idx in range(bsize):
            t_pre0 = time.perf_counter()
            # Filter active cameras if empty_cameras slots exist
            active_imgs: List[torch.Tensor] = []
            for im, im_m in zip(images, img_masks, strict=False):
                if bool(torch.as_tensor(im_m[b_idx]).item()):
                    active_imgs.append(im[b_idx])
            if len(active_imgs) == self.mk.num_cameras:
                sel_imgs = active_imgs
                cam_valid = tuple([True] * self.mk.num_cameras)
            else:
                sel_imgs = [im[b_idx] for im in images[: self.mk.num_cameras]]
                cam_valid = tuple(bool(torch.as_tensor(im_m[b_idx]).item()) for im_m in img_masks[: self.mk.num_cameras])
                while len(sel_imgs) < self.mk.num_cameras:
                    sel_imgs.append(torch.full_like(sel_imgs[0], -1.0))
                    cam_valid = (*cam_valid, False)

            im2col = torch.cat([self._neg1_1_chw_to_im2col(im) for im in sel_imgs], dim=0).to(torch.bfloat16).contiguous()

            # Already-normalized state -> [32, 64] bf16
            st_vec = state[b_idx].detach().cpu().float().reshape(-1)
            st_2t = torch.zeros(TILE, 2 * TILE, dtype=torch.bfloat16)
            st_2t[TILE - 1, : min(SC.STATE_DIM, st_vec.numel())] = st_vec[: SC.STATE_DIM].to(torch.bfloat16)
            st_2t[TILE - 1, TILE] = 1.0

            # Initial noise -> [action_row_bucket, 32] fp32
            nz_src = noise_all[b_idx].detach().cpu().float()
            nz_pad = torch.zeros(self.mk.action_row_bucket, SC.ACTION_DIM, dtype=torch.float32)
            nz_pad[: min(self.mk.action_row_bucket, nz_src.shape[0]), : min(SC.ACTION_DIM, nz_src.shape[1])] = nz_src[
                : self.mk.action_row_bucket, : SC.ACTION_DIM
            ]

            # Language tokens -> smallest fitting compiled prompt bucket
            tok_row = lang_tokens[b_idx].detach().cpu().to(torch.int32)
            msk_row = lang_masks[b_idx].detach().cpu().bool()
            n_valid = int(msk_row.sum().item())
            bucket = self.mk.prompt_buckets[-1]
            for pb in self.mk.prompt_buckets:
                if n_valid <= pb - 1:
                    bucket = pb
                    break
            n_eff = min(n_valid, bucket - 1)
            ids_tuple = tuple(int(x) for x in tok_row[:n_eff].tolist())
            text_host = self._get_cached_token_host(bucket, ids_tuple, n_eff, cam_valid)

            h_im2col = ttnn.from_torch(im2col, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            h_state = ttnn.from_torch(st_2t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            h_noise = ttnn.from_torch(nz_pad, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            t_pre1 = time.perf_counter()

            # Upload into sealed fixed-address buffers & replay Metal trace
            self.mk.registry.verify()
            put = ttnn.copy_host_to_device_tensor
            put(h_im2col, self.mk.im2col_buf)
            put(h_state, self.mk.state_buf)
            put(h_noise, self.mk.noise_buf)

            text_key = (bucket, ids_tuple, n_eff, cam_valid)
            if self.mk._resident_text_key.get(bucket) != text_key:
                bb = self.mk.bucket_bufs[bucket]
                for k in ("tokens", "mask_2d", "cos_p", "sin_p", "exp_pmask"):
                    put(text_host[k], bb[k])
                self.mk._resident_text_key[bucket] = text_key
            exp_key = (self.mk.action_row_bucket, text_host["n_valid_prefix"])
            if self.mk._resident_expert_key != exp_key:
                put(text_host["smask"], self.mk.smask_buf)
                put(text_host["cos_ev"], self.mk.cos_ev_buf)
                put(text_host["sin_ev"], self.mk.sin_ev_buf)
                put(text_host["cos_od"], self.mk.cos_od_buf)
                put(text_host["sin_od"], self.mk.sin_od_buf)
                self.mk._resident_expert_key = exp_key
            t_up1 = time.perf_counter()

            ttnn.execute_trace(self.mk.device, self.mk.traces[bucket], cq_id=0, blocking=False)
            ttnn.synchronize_device(self.mk.device)
            t_dev1 = time.perf_counter()

            out_norm = ttnn.to_torch(self.mk.out_buf).to(torch.float32)[:seq_s, :max_action_dim].clone()
            if out_norm.shape[1] < max_action_dim:
                out_norm = F.pad(out_norm, (0, max_action_dim - out_norm.shape[1]))
            outputs.append(out_norm)
            tot_pre_ms += (t_pre1 - t_pre0) * 1e3
            tot_up_ms += (t_up1 - t_pre1) * 1e3
            tot_dev_ms += (t_dev1 - t_up1) * 1e3

        self.last_timing_ms = {
            "device_ms": tot_dev_ms,
            "upload_ms": tot_up_ms,
            "preprocess_ms": tot_pre_ms,
            "total_ms": (time.perf_counter() - t_all0) * 1e3,
        }
        return torch.stack(outputs, dim=0).to(device=device, dtype=torch.float32)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.mk.close()


class TTPI0MegakernelAdapter:
    """Drop-in ``PI0Policy.model.sample_actions`` adapter running ``PI0Megakernel`` (~28 ms on Blackhole).

    Transparently drops uniformly masked ``empty_cameras`` slots and preserves 100% of upstream
    ``PI0Policy`` (preprocessor, postprocessor, ``select_action`` queue, ``predict_action_chunk``,
    ``reset``, Zenoh ``PolicyRunner``, and ``lerobot-eval``).
    """

    supports_rtc_trained: bool = False

    def __init__(
        self,
        pt_policy: Any,
        *,
        weights_repo: Optional[Union[str, Path]] = None,
        device: Any = None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        fallback_engine: Any = None,
        **megakernel_kwargs: Any,
    ) -> None:
        from tt_lerobot.megakernel.pi0.model import PI0Megakernel

        self.pt_policy = pt_policy
        self.fallback_engine = fallback_engine
        self.last_timing_ms: Dict[str, float] = {}
        self._closed: bool = False
        self._dispatch = dispatch
        self._device_id = int(device_id)
        self._mk_kwargs = dict(megakernel_kwargs)

        cfg = pt_policy.config
        src_path = weights_repo or getattr(cfg, "pretrained_path", None)
        if src_path is None:
            raise ValueError(
                "TTPI0MegakernelAdapter requires policy.config.pretrained_path or explicit weights_repo."
            )
        self.weights_repo = str(src_path)

        img_feats = getattr(cfg, "image_features", None) or {}
        real_cams = sum(1 for k in img_feats if "empty_camera" not in k)
        num_cameras = int(self._mk_kwargs.pop("num_cameras", real_cams or 2))
        num_steps = int(self._mk_kwargs.pop("num_steps", getattr(cfg, "num_inference_steps", 10)))
        chunk_size = int(self._mk_kwargs.pop("action_horizon", getattr(cfg, "chunk_size", 50)))
        do_warmup = bool(self._mk_kwargs.pop("warmup", True))
        prompt_buckets = self._mk_kwargs.pop("prompt_buckets", None)

        self.mk = PI0Megakernel(
            self.weights_repo,
            device=device,
            device_id=self._device_id,
            dispatch=self._dispatch,
            num_cameras=num_cameras,
            action_horizon=chunk_size,
            num_steps=num_steps,
            prompt_buckets=prompt_buckets,
            **self._mk_kwargs,
        )
        if do_warmup:
            self.mk.warmup(num_steps=num_steps)
        self.kernel_digest = self.mk.kernel_digest

    def info(self) -> Dict[str, Any]:
        return self.mk.info()

    @torch.no_grad()
    def sample_actions(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        noise=None,
        num_steps=None,
        **kwargs,
    ) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("TTPI0MegakernelAdapter is closed")

        m = self.pt_policy.model
        cfg = self.pt_policy.config
        if hasattr(m, "_rtc_enabled") and m._rtc_enabled():
            if self.fallback_engine is not None:
                return self.fallback_engine.sample_actions(
                    images, img_masks, lang_tokens, lang_masks, state, noise=noise, num_steps=num_steps, **kwargs
                )
            raise NotImplementedError(
                "TTPI0MegakernelAdapter supports chunk-only execution; pass engine='ttml' or engine='auto' for RTC."
            )

        bsize = int(lang_tokens.shape[0])
        device = lang_tokens.device
        seq_s = int(cfg.chunk_size)
        max_action_dim = int(cfg.max_action_dim)
        steps = int(num_steps if num_steps is not None else cfg.num_inference_steps)

        if noise is None:
            noise_all = m.sample_noise((bsize, seq_s, max_action_dim), device).float()
        else:
            noise_all = noise.to(device=device, dtype=torch.float32)

        # Drop uniformly masked empty_cameras slots
        active_indices: List[int] = []
        for idx, im_m in enumerate(img_masks):
            mb = torch.as_tensor(im_m).bool()
            if bool(mb.all()):
                active_indices.append(idx)
            elif bool(mb.any()):
                raise RuntimeError(
                    "TTPI0MegakernelAdapter requires each camera slot to be uniformly valid or uniformly masked"
                )
        if not active_indices:
            raise RuntimeError("TTPI0MegakernelAdapter received zero valid (unmasked) cameras")
        if len(active_indices) != self.mk.cameras:
            raise RuntimeError(
                f"TTPI0MegakernelAdapter initialized for {self.mk.cameras} active camera(s), "
                f"but received {len(active_indices)}."
            )

        t_all0 = time.perf_counter()
        tot_dev_ms = 0.0
        outputs: List[torch.Tensor] = []
        for b_idx in range(bsize):
            cam_imgs = [images[i][b_idx : b_idx + 1] for i in active_indices]
            act_b, lat_ms = self.mk.sample_actions(
                cam_imgs,
                lang_tokens[b_idx : b_idx + 1],
                lang_masks[b_idx : b_idx + 1],
                state[b_idx : b_idx + 1],
                noise=noise_all[b_idx : b_idx + 1],
                num_steps=steps,
                prompt_bucket=kwargs.get("prompt_bucket"),
                return_latency_ms=True,
            )
            outputs.append(act_b[0])
            tot_dev_ms += float(lat_ms)

        self.last_timing_ms = {
            "device_ms": tot_dev_ms,
            "total_ms": (time.perf_counter() - t_all0) * 1e3,
        }
        return torch.stack(outputs, dim=0).to(device=device, dtype=torch.float32)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.mk.close()


def attach_tt_megakernel(
    policy: Any,
    *,
    weights_repo: Optional[Union[str, Path]] = None,
    device: Any = None,
    device_id: int = 0,
    dispatch: Optional[str] = None,
    backend: Any = None,
    backend_spec: Optional[str] = None,
    fallback_engine: Any = None,
    **megakernel_kwargs: Any,
) -> Any:
    """Attach a Blackhole persistent megakernel to an already-loaded LeRobot policy."""
    if isinstance(policy, TTUniversalMegakernelPolicy):
        return policy

    policy_type = str(getattr(policy.config, "type", "") or "").strip().lower()
    if policy_type == "pi05":
        from .tt_pi05_adapter import attach_tt_pi05_megakernel

        return attach_tt_pi05_megakernel(
            policy,
            backend=backend,
            backend_spec=backend_spec,
            checkpoint_path=str(weights_repo) if weights_repo is not None else None,
            mesh_device=device,
            fallback_engine=fallback_engine,
        )

    if policy_type == "smolvla":
        adapter = TTSmolVLAMegakernelAdapter(
            policy,
            weights_repo=weights_repo,
            device=device,
            device_id=device_id,
            dispatch=dispatch,
            fallback_engine=fallback_engine,
            **megakernel_kwargs,
        )
        policy.model.sample_actions = adapter.sample_actions
        policy._tt_inference_engine = adapter
        return adapter

    if policy_type == "pi0":
        adapter = TTPI0MegakernelAdapter(
            policy,
            weights_repo=weights_repo,
            device=device,
            device_id=device_id,
            dispatch=dispatch,
            fallback_engine=fallback_engine,
            **megakernel_kwargs,
        )
        policy.model.sample_actions = adapter.sample_actions
        policy._tt_inference_engine = adapter
        return adapter

    if policy_type in MEGAKERNEL_POLICY_SPECS:
        repo = weights_repo or getattr(policy.config, "pretrained_path", None)
        mk_pol = TTUniversalMegakernelPolicy(
            policy_type,
            repo,
            config=policy.config,
            device=device,
            device_id=device_id,
            dispatch=dispatch,
            **megakernel_kwargs,
        )
        policy.predict_action_chunk = mk_pol.predict_action_chunk
        policy.select_action = mk_pol.select_action
        policy.reset = mk_pol.reset
        object.__setattr__(policy, "_tt_inference_engine", mk_pol)
        return mk_pol

    raise ValueError(
        f"Policy type {policy_type!r} does not have a Blackhole megakernel "
        f"(supported: {sorted(SUPPORTED_MEGAKERNEL_POLICIES)})."
    )


# ---------------------------------------------------------------------------
# Unified FastAPI HTTP Server Helper (ALL 22 MEGAKERNEL_CATALOG models)
# ---------------------------------------------------------------------------


def _decode_b64_rgb(b64_str: str) -> np.ndarray:
    from PIL import Image

    raw = base64.b64decode(b64_str)
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)


def create_megakernel_app(policy: TTUniversalMegakernelPolicy) -> Any:
    """Build a standard FastAPI app (``/health``, ``/info``, ``/reset``, ``/predict``) for any megakernel policy."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, ConfigDict, Field

    class _PredictRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")

        images: List[str] = Field(..., description="Base64-encoded RGB PNG/JPEG camera frames")
        prompt: Optional[str] = Field(None, description="Natural-language task instruction")
        instruction: Optional[str] = Field(None, description="Alias for prompt")
        state: Optional[List[float]] = Field(None, description="Robot proprioceptive state vector")
        seed: Optional[int] = Field(None, description="Optional flow-matching RNG seed")
        prompt_bucket: Optional[int] = Field(None, description="Optional compiled prompt bucket override")
        num_steps: Optional[int] = Field(None, description="Optional runtime denoising step count")
        reset: bool = Field(False, description="Reset streaming episode state before prediction")

    app = FastAPI(
        title=f"tt-lerobot Blackhole Megakernel Server ({policy.policy_type})",
        version="1.0.0",
    )
    lock = threading.Lock()
    state_meta = {"requests": 0}

    @app.get("/health")
    @app.get("/v1/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok" if not policy._closed else "closed",
            "policy_type": policy.policy_type,
            "kernel_digest": policy.kernel_digest,
        }

    @app.get("/info")
    def info() -> Dict[str, Any]:
        d = policy.info()
        d["status"] = "ok" if not policy._closed else "closed"
        d["requests"] = state_meta["requests"]
        return d

    @app.post("/reset")
    def reset() -> Dict[str, Any]:
        with lock:
            policy.reset()
        return {"status": "ok"}

    @app.post("/predict")
    def predict(req: _PredictRequest) -> Dict[str, Any]:
        text = req.instruction if req.instruction is not None else (req.prompt or "")
        t_dec0 = time.perf_counter()
        try:
            imgs = [_decode_b64_rgb(b) for b in req.images]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc
        decode_ms = (time.perf_counter() - t_dec0) * 1e3

        batch: Dict[str, Any] = {"images": imgs, "task": text}
        if req.state is not None:
            batch["observation.state"] = np.asarray(req.state, dtype=np.float32)

        try:
            with lock:
                if req.reset:
                    policy.reset()
                chunk = policy.predict_action_chunk(
                    batch,
                    seed=req.seed,
                    prompt_bucket=req.prompt_bucket,
                    num_steps=req.num_steps,
                )
                state_meta["requests"] += 1
                timing = dict(policy.last_timing_ms)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Inference failed: {type(exc).__name__}: {exc}") from exc

        timing["decode_ms"] = round(decode_ms, 2)
        return {
            "policy_type": policy.policy_type,
            "actions": chunk[0].cpu().numpy().tolist(),
            "timing_ms": timing,
        }

    return app


def launch_megakernel_server(
    policy_type: str,
    weights_repo: Optional[Union[str, Path]] = None,
    *,
    host: str = "0.0.0.0",
    port: int = 20000,
    device_id: int = 0,
    dispatch: Optional[str] = None,
    **kwargs: Any,
) -> None:
    """Load any of the 22 modular persistent Blackhole megakernels and serve it over FastAPI + Uvicorn."""
    import uvicorn

    policy = TTUniversalMegakernelPolicy(
        policy_type,
        weights_repo,
        device_id=device_id,
        dispatch=dispatch,
        **kwargs,
    )
    try:
        app = create_megakernel_app(policy)
        uvicorn.run(app, host=host, port=int(port))
    finally:
        policy.close()
