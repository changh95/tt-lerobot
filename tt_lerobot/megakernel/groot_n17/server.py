# SPDX-License-Identifier: Apache-2.0
"""FastAPI HTTP policy server for the 100% persistent bfp8 Blackhole GR00T-N1.7-3B megakernel.

Compatible with ``GR00T-N1.7-3B-p150``'s ``/health``, ``/info``, ``/demo``, and ``/predict`` endpoints,
plus runtime ``num_steps`` (1..16) support without trace recapture.

Strict zero-UMD invariant: importing this module never imports ``ttnn`` or claims any Tenstorrent device.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from PIL import Image, UnidentifiedImageError
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from .config import (
    ACTION_HORIZON,
    DEFAULT_EMBODIMENT,
    DEFAULT_NUM_STEPS,
    DEFAULT_SEED,
    DEFAULT_WEIGHTS_REPO,
    DEFAULT_WEIGHTS_REVISION,
    DROID_ACTION_GROUPS,
    DROID_CAMERAS,
    FRAMES_PER_CAMERA,
    MAX_ACTION_DIM,
    STEP_RANGE,
)

Frames = Union[str, List[str]]
StateArray = Union[List[float], List[List[float]]]
NoiseArray = Union[List[List[float]], List[List[List[float]]]]

def _resolve_demo_dir() -> Path:
    env_dir = os.environ.get("GR00T_DEMO_DIR")
    if env_dir:
        return Path(env_dir)
    for cand in (
        Path("/opt/tt-metal/gr00t_p150/demo/n17"),
        Path("/home/ttuser/experiments/gr00t/GR00T-N1.7-3B-p150/code/gr00t_p150/demo/n17"),
    ):
        if cand.is_dir():
            return cand
    return Path("/opt/tt-metal/gr00t_p150/demo/n17")


DEFAULT_DEMO_DIR = _resolve_demo_dir()


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    images: Dict[str, Frames] = Field(..., description="DROID camera key -> 2 base64 PNG/JPEG frames [t-15, t]")
    state: Dict[str, StateArray] = Field(..., description="DROID raw state groups: eef_9d (9), gripper_position (1), joint_position (7)")
    instruction: str = Field(..., validation_alias=AliasChoices("instruction", "language", "prompt"))
    embodiment: Optional[str] = Field(None)
    seed: Optional[int] = Field(None, ge=0, le=2**63 - 1)
    noise: Optional[NoiseArray] = Field(None)
    state_dtype: Optional[str] = Field("float32")
    num_steps: Optional[int] = Field(None, ge=STEP_RANGE[0], le=STEP_RANGE[1])
    return_normalized: bool = Field(False)


class _ServerState:
    def __init__(self) -> None:
        self.model: Any = None
        self.ready: bool = False
        self.error: Optional[str] = None
        self.lock = threading.Lock()
        self.requests: int = 0


_DECODE_POOL = ThreadPoolExecutor(max_workers=4)


def _decode_frame(b64: str, where: str) -> np.ndarray:
    payload = b64.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]
    try:
        raw = base64.b64decode(payload, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"{where}: invalid base64 ({exc})") from None
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is not None:
        return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        im.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"{where}: invalid image ({exc})") from None
    return np.ascontiguousarray(np.asarray(im, dtype=np.uint8))


def load_demo_request(demo_dir: Path = DEFAULT_DEMO_DIR) -> Dict[str, Any]:
    obs = json.loads((demo_dir / "observation.json").read_text())
    noise = json.loads((demo_dir / "noise.json").read_text())
    images = {
        cam: [base64.b64encode((demo_dir / f).read_bytes()).decode("ascii") for f in files]
        for cam, files in obs["cameras"].items()
    }
    return {
        "images": images,
        "state": obs["state"],
        "instruction": obs["instruction"],
        "embodiment": obs["embodiment"],
        "state_dtype": obs.get("state_dtype", "float32"),
        "noise": noise["data"],
        "return_normalized": True,
    }


def _build_model_from_env():
    from .model import GR00TN17Megakernel

    weights = (
        os.environ.get("GR00T_WEIGHTS_DIR")
        or os.environ.get("GR00T_WEIGHTS")
        or os.environ.get("HF_MODEL")
        or DEFAULT_WEIGHTS_REPO
    )
    revision = (
        os.environ.get("TT_WEIGHTS_REVISION")
        or os.environ.get("TT_MODEL_WEIGHTS_REVISION")
        or DEFAULT_WEIGHTS_REVISION
    )
    embodiment = os.environ.get("GR00T_EMBODIMENT") or DEFAULT_EMBODIMENT
    tok_dir = os.environ.get("GR00T_TOKENIZER_DIR_N17") or os.environ.get("GR00T_TOKENIZER_DIR")
    dispatch = os.environ.get("TT_MK_DISPATCH") or os.environ.get("PI05_DISPATCH") or "tensix"
    device_id = int(os.environ.get("TT_DEVICE_ID", "0"))
    num_steps = int(os.environ.get("GR00T_NUM_STEPS", str(DEFAULT_NUM_STEPS)))
    return GR00TN17Megakernel.from_pretrained(
        weights,
        revision=revision,
        embodiment=embodiment,
        tokenizer_dir=tok_dir,
        device_id=device_id,
        dispatch=dispatch,
        num_steps=num_steps,
    )


def create_app(model: Any = None) -> FastAPI:
    """Create FastAPI app (pass an existing ``GR00TN17Megakernel`` instance for in-process testing)."""
    st = _ServerState()
    if model is not None:
        st.model = model
        st.ready = True

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        owns = st.model is None
        if owns:
            try:
                st.model = _build_model_from_env()
                st.ready = True
            except BaseException as exc:
                st.error = f"{type(exc).__name__}: {exc}"
                raise
        try:
            yield
        finally:
            if owns:
                st.ready = False
                with st.lock:
                    if st.model is not None:
                        st.model.close()
                        st.model = None

    application = FastAPI(
        title="GR00T-N1.7-3B 100% Persistent bfp8 Blackhole Megakernel Server",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.groot = st

    @application.get("/health")
    @application.get("/v1/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok" if st.ready else ("error" if st.error else "starting"),
            "model": "GR00T-N1.7-3B-megakernel",
            "error": st.error,
        }

    @application.get("/info")
    def info() -> Dict[str, Any]:
        if st.model is None:
            return {"status": "starting" if not st.error else "error", "error": st.error}
        d = st.model.info()
        d["status"] = "ok" if st.ready else "starting"
        d["requests"] = st.requests
        d["name"] = "GR00T-N1.7-3B-p150"
        d["version"] = "n17"
        d["inputs"] = {
            "embodiment": st.model.preset.embodiment,
            "embodiment_id": st.model.preset.embodiment_id,
            "layout": st.model.preset.layout,
            "cameras": list(DROID_CAMERAS),
            "frames_per_camera": FRAMES_PER_CAMERA,
        }
        d["weights"] = {
            "repo": os.environ.get("HF_MODEL") or DEFAULT_WEIGHTS_REPO,
            "revision": os.environ.get("TT_WEIGHTS_REVISION") or DEFAULT_WEIGHTS_REVISION,
        }
        d["stage"] = {
            "served": "4stage-persistent-megakernel",
            "dit_backend": "megakernel",
            "mk_arena_dtype": "bfp8_b",
            "num_command_queues": 1,
        }
        return d

    @application.get("/demo")
    def demo() -> Dict[str, Any]:
        demo_dir = _resolve_demo_dir()
        if not demo_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Demo dir {demo_dir} not present")
        return {
            "request": load_demo_request(demo_dir),
            "expected": json.loads((demo_dir / "expected.json").read_text()),
        }

    @application.post("/predict")
    def predict(req: PredictRequest) -> Dict[str, Any]:
        if not st.ready or st.model is None:
            raise HTTPException(status_code=503, detail="model is not ready")
        if req.embodiment is not None and req.embodiment != st.model.preset.embodiment:
            raise HTTPException(status_code=400, detail=f"Unsupported embodiment {req.embodiment!r}")
        if set(req.images.keys()) != set(DROID_CAMERAS):
            raise HTTPException(status_code=400, detail=f"Expected cameras {list(DROID_CAMERAS)}, got {sorted(req.images)}")
        if req.noise is not None and req.seed is not None:
            raise HTTPException(status_code=400, detail="Provide either seed or noise, not both")

        t0 = time.perf_counter()
        tasks = []
        for cam in DROID_CAMERAS:
            v = req.images[cam]
            frames = [v] if isinstance(v, str) else list(v)
            if len(frames) != FRAMES_PER_CAMERA:
                raise HTTPException(status_code=400, detail=f"{cam}: expected {FRAMES_PER_CAMERA} frames, got {len(frames)}")
            for i, f in enumerate(frames):
                tasks.append((cam, f, f"{cam}[{i}]"))
        futs = [_DECODE_POOL.submit(_decode_frame, f, w) for _, f, w in tasks]
        decoded = [fu.result() for fu in futs]
        images_np: Dict[str, np.ndarray] = {}
        idx = 0
        for cam in DROID_CAMERAS:
            images_np[cam] = np.stack(decoded[idx : idx + FRAMES_PER_CAMERA], axis=0)
            idx += FRAMES_PER_CAMERA
        state_np = {k: np.asarray(v, dtype=np.float32) for k, v in req.state.items()}
        noise_t = None
        if req.noise is not None:
            arr = np.asarray(req.noise, dtype=np.float32)
            if arr.ndim == 2:
                arr = arr[None]
            if arr.shape != (1, ACTION_HORIZON, MAX_ACTION_DIM):
                raise HTTPException(status_code=400, detail=f"Invalid noise shape {arr.shape}")
            noise_t = torch.from_numpy(arr)
        t_dec = time.perf_counter()

        try:
            with st.lock, torch.inference_mode():
                out = st.model.predict(
                    images_np,
                    state_np,
                    req.instruction,
                    noise=noise_t,
                    seed=req.seed if req.noise is None else None,
                    num_steps=req.num_steps,
                )
                st.requests += 1
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        t_end = time.perf_counter()

        resp: Dict[str, Any] = {
            "actions": {g: out.actions[g][0].tolist() for g in DROID_ACTION_GROUPS},
            "action_horizon": ACTION_HORIZON,
            "action_keys": list(DROID_ACTION_GROUPS),
            "action_dims": {g: int(out.actions[g].shape[-1]) for g in DROID_ACTION_GROUPS},
            "normalized": False,
            "embodiment": st.model.preset.embodiment,
            "embodiment_id": st.model.preset.embodiment_id,
            "version": "n17",
            "model": "GR00T-N1.7-3B-p150",
            "layout": st.model.preset.layout,
            "seq_len": out.seq_len,
            "prompt_tokens": out.prompt_tokens,
            "num_steps": out.num_steps,
            "noise_source": "client" if req.noise is not None else "seed",
            "seed": out.seed,
            "timing_ms": {
                "decode": round((t_dec - t0) * 1000.0, 3),
                "encode": round(out.preprocess_ms, 3),
                "upload": round(out.upload_ms, 3),
                "device": round(out.device_ms, 3),
                "decode_actions": round(out.readback_post_ms, 3),
                "total": round((t_end - t0) * 1000.0, 3),
            },
        }
        if req.return_normalized:
            resp["action_pred_normalized"] = out.action_pred_normalized[0].tolist()
        return resp

    return application


app = create_app()
