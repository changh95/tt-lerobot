#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""FastAPI HTTP inference server for the 3-stage 8-bank ``bfloat8_b`` Wall-OSS-0.5 Blackhole megakernel.

Endpoints:
  - ``GET /health``    -> ``{"status": "ok"}``
  - ``GET /info``      -> model geometry, compiled prompt buckets, runtime step range, kernel digest
  - ``POST /predict``  -> accepts ``{images: [b64_face, b64_right_wrist], instruction|prompt, state?,
                            seed?, num_steps?, prompt_bucket?, return_normalized?}`` and returns
                            ``{actions, shape, normalized, prompt_bucket, prefix_len, num_steps, seed,
                            model, timing_ms}``.
"""

from __future__ import annotations

import argparse
import base64
import io
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from . import config as C
from .model import WallOSS05Megakernel


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    images: List[str] = Field(..., description="Exactly 2 base64 PNG/JPEG RGB images [face_view, right_wrist_view]")
    instruction: Optional[str] = Field(default=None, description="Natural-language task instruction")
    prompt: Optional[str] = Field(default=None, description="Alias for instruction")
    state: Optional[List[float]] = Field(default=None, description="Optional up-to-26D proprioceptive state (default zeros)")
    seed: Optional[int] = Field(default=0, ge=0, le=2**63 - 1, description="Deterministic noise seed (default 0)")
    num_steps: Optional[int] = Field(default=None, ge=1, le=C.MAX_NUM_STEPS, description="Runtime Euler steps (1..16, zero recapture)")
    prompt_bucket: Optional[int] = Field(default=None, description="Optional explicit compiled bucket (704 or 768)")
    return_normalized: bool = Field(default=False, description="Return model-space normalized actions instead of unnormalized")


PredictRequest.model_rebuild()


def _decode_image_b64(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str, validate=False)
    with Image.open(io.BytesIO(raw)) as im:
        if im.mode != "RGB":
            im = im.convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def create_app(model: Any) -> FastAPI:
    app = FastAPI(title="wall_oss_05 Blackhole 8-Bank bfp8 Persistent Megakernel Server", version="1.0.0")
    lock = threading.Lock()

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    @app.get("/info")
    def info() -> Dict[str, Any]:
        return model.info()

    @app.post("/predict")
    def predict(req: PredictRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if len(req.images) != C.V_N_CAM:
            raise HTTPException(
                status_code=400, detail=f"Expected exactly {C.V_N_CAM} camera images, got {len(req.images)}"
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
            with lock:
                actions, timing, bkt, n_pre = model.predict(
                    imgs,
                    text,
                    req.state,
                    seed=req.seed,
                    num_steps=req.num_steps,
                    prompt_bucket=req.prompt_bucket,
                    return_normalized=req.return_normalized,
                )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e)) from e

        n_steps = model.default_num_steps if req.num_steps is None else int(req.num_steps)
        return {
            "actions": actions.tolist(),
            "shape": [C.E_CHUNK_SIZE, C.E_ACTION_DIM],
            "normalized": bool(req.return_normalized),
            "prompt_bucket": int(bkt),
            "prefix_len": int(n_pre),
            "num_steps": n_steps,
            "seed": req.seed,
            "model": "wall_oss_05",
            "timing_ms": {
                "decode": round(decode_ms, 3),
                "preprocess": round(decode_ms + timing["preprocess"], 3),
                "inference": round(timing["inference"], 3),
                "total": round(decode_ms + timing["total"], 3),
            },
        }

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Serve Wall-OSS-0.5 3-stage persistent Blackhole megakernel.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=20005)
    parser.add_argument("--checkpoint", default=C.REPO_ID)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--dispatch", default=None)
    parser.add_argument("--num-steps", type=int, default=C.DEFAULT_NUM_STEPS)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    model = WallOSS05Megakernel.from_pretrained(
        args.checkpoint,
        device_id=args.device_id,
        dispatch=args.dispatch,
        num_steps=args.num_steps,
        local_files_only=args.local_files_only,
    )
    app = create_app(model)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        model.close()


def _build_model_from_env():
    import os

    weights = os.environ.get("WALL_OSS_05_WEIGHTS") or os.environ.get("HF_MODEL") or C.REPO_ID
    return WallOSS05Megakernel.from_pretrained(
        weights,
        device_id=int(os.environ.get("TT_DEVICE_ID", "0")),
        dispatch=os.environ.get("PI05_DISPATCH", "tensix"),
        num_steps=int(os.environ.get("WALL_OSS_05_NUM_STEPS", str(C.DEFAULT_NUM_STEPS))),
    )


from tt_lerobot.megakernel.common import make_lazy_asgi_app as _make_lazy_asgi_app

app = _make_lazy_asgi_app("wall-oss-0.5-base-p150", _build_model_from_env, create_app)


if __name__ == "__main__":
    main()
