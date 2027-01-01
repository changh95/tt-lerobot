#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""FastAPI HTTP inference server for ``changh95/cosmos3-nano-base-p300x2`` (1x2 / 1x4 Fabric TP)."""

from __future__ import annotations

import base64
import io
import os
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

from tt_lerobot.megakernel.common import make_lazy_asgi_app


class PredictRequest(BaseModel):
    images: List[str] = Field(..., description="Base64-encoded RGB images [agentview, wrist]")
    prompt: str = Field(..., description="Natural language task instruction")
    state: Optional[List[float]] = None
    seed: Optional[int] = 0
    num_steps: Optional[int] = None
    sampler: Optional[str] = None
    prompt_bucket: Optional[int] = None


PredictRequest.model_rebuild()


def _decode_image_b64(b64_str: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64_str))).convert("RGB"), dtype=np.uint8)


def create_app(model: Any) -> FastAPI:
    lock = threading.Lock()
    api = FastAPI(title="cosmos3-nano-base-p300x2 Fabric TP Server", version="1.0.0")

    @api.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "model": "cosmos3-nano-base-p300x2", "tp_size": model.tp_size}

    @api.get("/info")
    def info() -> Dict[str, Any]:
        return model.info()

    @api.post("/predict")
    def predict(req: PredictRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            imgs = [_decode_image_b64(s) for s in req.images]
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Bad image: {e}") from e
        with lock:
            kwargs: Dict[str, Any] = {"seed": req.seed}
            if req.num_steps is not None:
                kwargs["num_steps"] = req.num_steps
            if req.sampler is not None:
                kwargs["sampler"] = req.sampler
            if req.prompt_bucket is not None:
                kwargs["prompt_bucket"] = req.prompt_bucket
            res = model.predict(imgs, req.prompt, req.state, **kwargs)
        actions = res.actions if hasattr(res, "actions") else res[0]
        dev_ms = float(getattr(res, "device_ms", getattr(res, "inference_ms", (time.perf_counter() - t0) * 1e3)))
        return {
            "actions": np.asarray(actions, dtype=np.float32).tolist(),
            "timing_ms": {"inference": round(dev_ms, 2), "total": round((time.perf_counter() - t0) * 1e3, 2)},
            "tp_size": model.tp_size,
        }

    return api


def _build_model_from_env():
    from tt_lerobot.megakernel.cosmos3_nano_tp.model import Cosmos3NanoTPMegakernel

    weights = os.environ.get("COSMOS3_NANO_WEIGHTS") or os.environ.get("HF_MODEL") or "lerobot/Cosmos3-Nano-Policy-LIBERO"
    tp_size = int(os.environ.get("TT_TP_SIZE", "4"))
    return Cosmos3NanoTPMegakernel.from_pretrained(
        weights,
        tp_size=tp_size,
        dispatch=os.environ.get("PI05_DISPATCH", "tensix"),
        num_steps=int(os.environ.get("COSMOS3_NANO_NUM_STEPS", "30")),
        warmup=True,
    )


app = make_lazy_asgi_app("cosmos3-nano-base-p300x2", _build_model_from_env, create_app)
