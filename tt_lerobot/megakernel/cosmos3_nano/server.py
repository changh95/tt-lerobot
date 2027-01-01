#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Standalone FastAPI HTTP inference server for ``changh95/cosmos3-nano-base-p150`` on Tenstorrent Blackhole.

Endpoints:
  - ``GET /health``   -> ``{"status": "ok"}``
  - ``GET /info``     -> compiled preset geometry, runtime settings, and kernel digest
  - ``POST /predict`` -> ``{images: [base64_agentview, base64_wrist], prompt: str, state?: [float...],
                           seed?: int, num_steps?: int (1..32), sampler?: "unipc"|"euler",
                           prompt_bucket?: int}``
                         -> ``{actions: [[float...]], timing_ms: {inference: float, vae: float, total: float},
                               prompt_bucket: int, num_steps: int, sampler: str}``
"""

import argparse
import base64
import io
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

# Allow running directly either inside tt-lerobot or from packaged HF repo `code/server/app.py`
_HERE = Path(__file__).resolve()
for _cand in (_HERE.parents[3], _HERE.parents[1]):
    if str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from tt_lerobot.megakernel.cosmos3_nano.model import Cosmos3NanoMegakernel


class PredictRequest(BaseModel):
    images: List[str] = Field(..., description="Base64-encoded RGB images [agentview, wrist]")
    prompt: str = Field(..., description="Natural language task instruction")
    state: Optional[List[float]] = Field(
        default=None, description="Optional robot state vector (unused by Cosmos3-Nano LIBERO)"
    )
    seed: Optional[int] = Field(default=0, description="Optional RNG seed for flow noise")
    num_steps: Optional[int] = Field(
        default=None, ge=1, le=32, description="Runtime denoising steps (1..32, zero recapture)"
    )
    sampler: Optional[str] = Field(default=None, description="ODE sampler ('unipc' or 'euler', zero recapture)")
    prompt_bucket: Optional[int] = Field(default=None, description="Optional explicit prompt bucket (128/192/256)")


PredictRequest.model_rebuild()


def _decode_image_b64(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.array(img, dtype=np.uint8, copy=True)


def create_app(model: Cosmos3NanoMegakernel) -> FastAPI:
    app = FastAPI(title="cosmos3-nano-base-p150 Blackhole Megakernel Server", version="1.0.0")
    lock = threading.Lock()

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    @app.get("/info")
    def info() -> Dict[str, Any]:
        return model.info()

    @app.post("/predict")
    def predict(req: PredictRequest) -> Dict[str, Any]:
        if len(req.images) != model.num_cameras:
            raise HTTPException(
                status_code=400,
                detail=f"Expected {model.num_cameras} camera images [agentview, wrist], got {len(req.images)}",
            )
        try:
            imgs = [_decode_image_b64(s) for s in req.images]
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to decode base64 image: {e}") from e

        try:
            with lock:
                pred = model.predict(
                    imgs,
                    req.prompt,
                    req.state,
                    seed=req.seed,
                    prompt_bucket=req.prompt_bucket,
                    num_steps=req.num_steps,
                    sampler=req.sampler,
                )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e)) from e

        return {
            "actions": pred.actions.tolist(),
            "timing_ms": {
                "inference": round(float(pred.device_ms), 3),
                "vae": round(float(pred.vae_ms), 3),
                "total": round(float(pred.total_ms), 3),
            },
            "prompt_bucket": int(pred.prompt_bucket),
            "num_steps": int(pred.num_steps),
            "sampler": pred.sampler,
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve cosmos3-nano-base-p150 persistent Blackhole megakernel.")
    parser.add_argument(
        "--weights",
        default=os.environ.get("COSMOS3_NANO_WEIGHTS", "lerobot/Cosmos3-Nano-Policy-LIBERO"),
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=20000)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--num-steps", type=int, default=30)
    parser.add_argument("--sampler", default="unipc", choices=("unipc", "euler"))
    parser.add_argument("--mm-fid", type=int, default=2)
    parser.add_argument("--att-fid", type=int, default=2)
    args = parser.parse_args()

    model = Cosmos3NanoMegakernel.from_pretrained(
        args.weights,
        device_id=args.device_id,
        dispatch=os.environ.get("PI05_DISPATCH", "tensix"),
        num_steps=args.num_steps,
        sampler=args.sampler,
        mm_fidelity=args.mm_fid,
        att_fidelity=args.att_fid,
        warmup=True,
    )
    app = create_app(model)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        model.close()


def _build_model_from_env():
    weights = (
        os.environ.get("COSMOS3_NANO_WEIGHTS")
        or os.environ.get("HF_MODEL")
        or "lerobot/Cosmos3-Nano-Policy-LIBERO"
    )
    return Cosmos3NanoMegakernel.from_pretrained(
        weights,
        device_id=int(os.environ.get("TT_DEVICE_ID", "0")),
        dispatch=os.environ.get("PI05_DISPATCH", "tensix"),
        num_steps=int(os.environ.get("COSMOS3_NANO_NUM_STEPS", "30")),
        sampler=os.environ.get("COSMOS3_NANO_SAMPLER", "unipc"),
        warmup=True,
    )


from tt_lerobot.megakernel.common import make_lazy_asgi_app as _make_lazy_asgi_app

app = _make_lazy_asgi_app("cosmos3-nano-base-p150", _build_model_from_env, create_app)


if __name__ == "__main__":
    main()
