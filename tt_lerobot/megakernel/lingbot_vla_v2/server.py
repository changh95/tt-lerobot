# SPDX-License-Identifier: Apache-2.0
"""FastAPI HTTP policy server for the 100% persistent Blackhole ``lingbot_vla_v2`` megakernel.

Strict Zero-UMD invariant: importing this module never imports ``ttnn`` or claims any Tenstorrent device.

Endpoints:
  - ``GET /health`` (alias ``GET /v1/health``)
  - ``GET /info``
  - ``POST /predict``
"""

from __future__ import annotations

import argparse
import base64
import binascii
import io
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from PIL import Image, UnidentifiedImageError
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from . import config as C

DEFAULT_CAMERA_KEYS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    images: Union[List[str], Dict[str, str]] = Field(
        ...,
        description="3 base64 PNG/JPEG RGB camera images as list [cam_high, cam_left_wrist, cam_right_wrist] or dict",
    )
    state: List[float] = Field(..., description="Raw robot proprioceptive state vector (14 floats for RoboTwin)")
    instruction: Optional[str] = Field(
        None,
        validation_alias=AliasChoices("instruction", "prompt", "task", "language"),
        description="Natural-language task instruction",
    )
    seed: Optional[int] = Field(0, ge=0, le=2**63 - 1, description="Flow-matching initial noise seed")
    noise: Optional[List[List[float]]] = Field(None, description="Optional explicit [50, 55] initial noise tensor")
    prompt_bucket: Optional[int] = Field(None, description="Optional compiled prompt bucket override (320/384/512)")
    num_steps: Optional[int] = Field(
        None, ge=1, le=C.MAX_NUM_STEPS, description="Runtime Euler steps (1..16, zero trace recapture)"
    )
    postprocess: bool = Field(True, description="Invert canonical slot map and unnormalize to raw robot action space")


class _ServerState:
    def __init__(self) -> None:
        self.model: Any = None
        self.ready: bool = False
        self.error: Optional[str] = None
        self.lock = threading.Lock()
        self.requests: int = 0


def _decode_b64_rgb(b64_str: str, where: str) -> np.ndarray:
    payload = b64_str.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]
    try:
        raw = base64.b64decode(payload, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"{where}: invalid base64 ({exc})") from None
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        im.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"{where}: invalid image ({exc})") from None
    return np.ascontiguousarray(np.asarray(im, dtype=np.uint8))


def _build_model_from_env():
    from .model import DEFAULT_WEIGHTS_REPO, LingBotVLAv2Megakernel

    weights = os.environ.get("LINGBOT_VLA_V2_WEIGHTS") or os.environ.get("HF_MODEL") or DEFAULT_WEIGHTS_REPO
    dispatch = os.environ.get("TT_MK_DISPATCH") or os.environ.get("PI05_DISPATCH") or "tensix"
    device_id = int(os.environ.get("TT_DEVICE_ID", "0"))
    num_steps = int(os.environ.get("LINGBOT_VLA_V2_NUM_STEPS", str(C.DEFAULT_NUM_STEPS)))
    return LingBotVLAv2Megakernel.from_pretrained(
        weights,
        device_id=device_id,
        dispatch=dispatch,
        num_steps=num_steps,
    )


def create_app(model: Any = None) -> FastAPI:
    """Create FastAPI app (pass an existing ``LingBotVLAv2Megakernel`` for in-process testing)."""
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
        title="LingBot-VLA 2.0 100% Persistent Blackhole Megakernel Server",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.lingbot_vla_v2 = st

    @application.get("/health")
    @application.get("/v1/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok" if st.ready else ("error" if st.error else "starting"),
            "model": "lingbot-vla-v2-p150",
            "error": st.error,
        }

    @application.get("/info")
    def info() -> Dict[str, Any]:
        if st.model is None:
            return {"status": "starting" if not st.error else "error", "error": st.error}
        d = st.model.info()
        d["status"] = "ok" if st.ready else "starting"
        d["requests"] = st.requests
        return d

    @application.post("/predict")
    def predict(req: PredictRequest) -> Dict[str, Any]:
        if not st.ready or st.model is None:
            raise HTTPException(status_code=503, detail=st.error or "model starting")
        t0 = time.perf_counter()
        if isinstance(req.images, dict):
            ordered = []
            for k in DEFAULT_CAMERA_KEYS:
                if k in req.images:
                    ordered.append((k, req.images[k]))
                elif f"observation.images.{k}" in req.images:
                    ordered.append((k, req.images[f"observation.images.{k}"]))
            if len(ordered) != len(req.images):
                ordered = list(req.images.items())
            imgs = [_decode_b64_rgb(v, f"images[{k}]") for k, v in ordered]
        else:
            imgs = [_decode_b64_rgb(v, f"images[{i}]") for i, v in enumerate(req.images)]
        decode_ms = (time.perf_counter() - t0) * 1e3

        noise_t = None
        if req.noise is not None:
            arr = np.asarray(req.noise, dtype=np.float32)
            if arr.shape != (C.CHUNK_SIZE, C.MAX_ACTION_DIM):
                raise HTTPException(
                    status_code=400, detail=f"Invalid noise shape {arr.shape}, expected ({C.CHUNK_SIZE}, {C.MAX_ACTION_DIM})"
                )
            noise_t = torch.from_numpy(arr)

        try:
            with st.lock:
                out = st.model.predict(
                    imgs,
                    req.instruction,
                    np.asarray(req.state, dtype=np.float32),
                    seed=req.seed if noise_t is None else None,
                    noise=noise_t,
                    num_steps=req.num_steps,
                    prompt_bucket=req.prompt_bucket,
                    postprocess=req.postprocess,
                )
                st.requests += 1
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"inference failed: {type(exc).__name__}: {exc}") from None

        return {
            "actions": out.actions.tolist(),
            "actions_canonical": out.actions_canonical.tolist(),
            "prompt_bucket": out.prompt_bucket,
            "seq_len": out.seq_len,
            "num_steps": out.num_steps,
            "timing_ms": {
                "decode": round(decode_ms, 2),
                "preprocess": round(out.preprocess_ms, 2),
                "upload": round(out.upload_ms, 2),
                "inference": round(out.device_ms, 2),
                "readback_post": round(out.readback_post_ms, 2),
                "total": round(decode_ms + out.total_ms, 2),
            },
        }

    return application


app = create_app()


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Serve LingBot-VLA 2.0 persistent Blackhole megakernel")
    parser.add_argument("--weights", default="lerobot/lingbot_vla_v2_robotwin")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=20000)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--dispatch", default=os.environ.get("TT_MK_DISPATCH", "tensix"))
    parser.add_argument("--num-steps", type=int, default=C.DEFAULT_NUM_STEPS)
    args = parser.parse_args()
    os.environ["LINGBOT_VLA_V2_WEIGHTS"] = args.weights
    os.environ["TT_DEVICE_ID"] = str(args.device_id)
    os.environ["TT_MK_DISPATCH"] = args.dispatch
    os.environ["LINGBOT_VLA_V2_NUM_STEPS"] = str(args.num_steps)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
