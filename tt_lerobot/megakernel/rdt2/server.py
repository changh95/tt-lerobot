#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""FastAPI HTTP inference server for the 3-stage 8-bank ``bfloat8_b`` RDT2-FM Blackhole megakernel.

Endpoints:
  - ``GET /health``    -> ``{"status": "ok"}``
  - ``GET /info``      -> model geometry, compiled presets, runtime step range, kernel digest
  - ``POST /predict``  -> accepts ``{images: [b64_left, b64_right], instruction|prompt, state?, seed?,
                            num_steps?, prompt_bucket?}`` and returns ``{actions, shape, normalized,
                            units, action_layout, chunk, prompt_bucket, num_tokens, num_steps, seed,
                            model, timing_ms}``.
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from . import config as C
from .model import RDT2Megakernel


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    images: List[str] = Field(..., description="Exactly 2 base64 PNG/JPEG wrist images [left_stereo, right_stereo]")
    instruction: Optional[str] = Field(default=None, description="Natural-language task instruction")
    prompt: Optional[str] = Field(default=None, description="Alias for instruction")
    state: Optional[List[float]] = Field(default=None, description="Optional 20-float proprioceptive state (default zeros)")
    seed: Optional[int] = Field(default=0, ge=0, le=2**63 - 1, description="Deterministic noise seed (default 0)")
    num_steps: Optional[int] = Field(default=None, ge=1, le=C.MAX_NUM_STEPS, description="Runtime Euler steps (1..16, zero recapture)")
    prompt_bucket: Optional[int] = Field(default=None, description="Optional explicit bucket (416, 448, 512)")


PredictRequest.model_rebuild()


class _ServerState:
    def __init__(self) -> None:
        self.model: Optional[RDT2Megakernel] = None
        self.ready: bool = False
        self.error: Optional[str] = None
        self.lock = threading.Lock()
        self.requests: int = 0


def _decode_image_b64(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str, validate=False)
    with Image.open(io.BytesIO(raw)) as im:
        if im.mode != "RGB":
            im = im.convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def _build_model_from_env() -> RDT2Megakernel:
    device_id = int(os.environ.get("TT_DEVICE_ID", "0"))
    dispatch = (
        os.environ.get("RDT2_DISPATCH")
        or os.environ.get("TT_MK_DISPATCH")
        or os.environ.get("PI05_DISPATCH")
        or "tensix"
    )
    if dispatch.strip().lower() == "worker":
        dispatch = "tensix"
    num_cameras = int(os.environ.get("RDT2_NUM_CAMERAS", "2"))
    num_steps = int(os.environ.get("RDT2_NUM_STEPS", str(C.DEFAULT_NUM_STEPS)))
    local_only = os.environ.get("RDT2_LOCAL_FILES_ONLY", "0") == "1"
    buckets_env = os.environ.get("RDT2_PROMPT_BUCKETS")
    if buckets_env:
        buckets = tuple(int(x.strip()) for x in buckets_env.split(",") if x.strip())
    else:
        buckets = C.SUPPORTED_PROMPT_BUCKETS
    model = RDT2Megakernel(
        device_id=device_id,
        dispatch=dispatch,
        num_cameras=num_cameras,
        num_steps=num_steps,
        prompt_buckets=buckets,
        local_files_only=local_only,
    )
    model.warmup()
    return model


def create_app(model: Optional[RDT2Megakernel] = None) -> FastAPI:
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
        title="rdt2-base-p150 Blackhole 8-Bank bfp8 Megakernel Server",
        version="2.0.0",
        lifespan=lifespan,
    )
    application.state.rdt2 = st

    @application.get("/health")
    @application.get("/v1/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok" if st.ready else ("error" if st.error else "starting"),
            "model": "rdt2-base-p150",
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

    @application.get("/v1/models")
    def v1_models() -> Dict[str, Any]:
        return {"object": "list", "data": [{"id": "rdt2-base-p150", "object": "model"}]}

    @application.post("/predict")
    def predict(req: PredictRequest) -> Dict[str, Any]:
        if not st.ready or st.model is None:
            raise HTTPException(status_code=503, detail=st.error or "model is not ready")
        t0 = time.perf_counter()
        if len(req.images) != st.model.cameras:
            raise HTTPException(
                status_code=400, detail=f"Expected exactly {st.model.cameras} camera images, got {len(req.images)}"
            )
        text = req.instruction if req.instruction is not None else req.prompt
        if not text or not text.strip():
            raise HTTPException(status_code=400, detail="Missing non-empty 'instruction' (or 'prompt')")
        try:
            imgs = [_decode_image_b64(s) for s in req.images]
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to decode base64 image: {e}") from e
        decode_ms = (time.perf_counter() - t0) * 1000.0

        try:
            with st.lock:
                actions, timing, bkt, n_tok = st.model.predict(
                    imgs,
                    text,
                    req.state,
                    seed=req.seed,
                    num_steps=req.num_steps,
                    prompt_bucket=req.prompt_bucket,
                )
                st.requests += 1
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e)) from e

        n_steps = st.model.default_num_steps if req.num_steps is None else int(req.num_steps)
        act_dim = st.model.action_dim
        return {
            "actions": actions.tolist(),
            "shape": [C.E_HORIZON, act_dim],
            "normalized": False,
            "units": C.ACTION_UNITS,
            "action_layout": C.ACTION_LAYOUT,
            "chunk": {"horizon": C.E_HORIZON, "action_dim": act_dim, "rate_hz": C.ACTION_RATE_HZ},
            "prompt_bucket": int(bkt),
            "num_tokens": int(n_tok),
            "num_steps": n_steps,
            "seed": req.seed,
            "model": "rdt2-base-p150",
            "timing_ms": {
                "decode": round(decode_ms, 3),
                "preprocess": round(decode_ms + timing["preprocess"], 3),
                "inference": round(timing["inference"], 3),
                "total": round(decode_ms + timing["total"], 3),
            },
        }

    return application


app = create_app()


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Serve RDT2-FM 3-stage persistent Blackhole megakernel.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=20000)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--dispatch", default=None)
    parser.add_argument("--num-steps", type=int, default=C.DEFAULT_NUM_STEPS)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    model = RDT2Megakernel(
        device_id=args.device_id,
        dispatch=args.dispatch,
        num_steps=args.num_steps,
        local_files_only=args.local_files_only,
    )
    model.warmup()
    app = create_app(model)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        model.close()


if __name__ == "__main__":
    main()
