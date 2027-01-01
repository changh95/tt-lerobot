#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""FastAPI HTTP inference server for ``changh95/pi0-base-p150`` on Tenstorrent Blackhole.

Endpoints:
  - ``GET /health``  -> ``{"status": "ok"}``
  - ``GET /info``    -> compiled preset geometry, runtime settings, and kernel digest
  - ``POST /predict`` -> ``{images: [base64_png_or_jpeg...], prompt: str, state: [float...],
                         seed?: int, num_steps?: int, prompt_bucket?: int}``
                         -> ``{actions: [[float...]], timing_ms: {inference: float}, prompt_bucket: int}``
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

# Allow running directly either inside tt-lerobot or from the packaged HF repo `code/server/app.py`
_HERE = Path(__file__).resolve()
for _cand in (_HERE.parents[4] if len(_HERE.parents) > 4 else _HERE.parent, _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent):
    if (_cand / "tt_lerobot").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

try:
    from tt_lerobot.megakernel.pi0 import PI0Megakernel
except ImportError:
    from pi0 import PI0Megakernel  # type: ignore[no-redef]


class PredictRequest(BaseModel):
    images: List[str] = Field(..., description="Base64-encoded RGB images (one per camera, e.g. [agentview, wrist])")
    prompt: str = Field(..., description="Natural language task instruction")
    state: List[float] = Field(..., description="Robot proprioceptive state vector (e.g. 8D LIBERO state)")
    seed: Optional[int] = Field(default=None, description="Optional RNG seed for flow-matching noise")
    num_steps: Optional[int] = Field(default=None, ge=1, le=16, description="Runtime Euler steps (1..16)")
    prompt_bucket: Optional[int] = Field(default=None, description="Optional explicit prompt bucket (32/64/128/224)")


PredictRequest.model_rebuild()


def _decode_image_b64(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.array(img, dtype=np.uint8, copy=True)


def create_app(model: PI0Megakernel) -> FastAPI:
    app = FastAPI(title="pi0-base-p150 Blackhole Megakernel Server", version="1.0.0")
    lock = threading.Lock()

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    @app.get("/info")
    def info() -> Dict[str, Any]:
        return model.info()

    @app.post("/predict")
    def predict(req: PredictRequest) -> Dict[str, Any]:
        if len(req.images) != model.cameras:
            raise HTTPException(
                status_code=400,
                detail=f"Expected {model.cameras} camera images, got {len(req.images)}",
            )
        try:
            imgs = [_decode_image_b64(s) for s in req.images]
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to decode base64 image: {e}") from e

        try:
            with lock:
                actions, infer_ms, bucket = model.predict(
                    imgs,
                    req.prompt,
                    req.state,
                    seed=req.seed,
                    num_steps=req.num_steps,
                    prompt_bucket=req.prompt_bucket,
                )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e)) from e

        return {
            "actions": actions.tolist(),
            "timing_ms": {"inference": round(float(infer_ms), 3)},
            "prompt_bucket": int(bucket),
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve pi0-base-p150 persistent Blackhole megakernel over HTTP.")
    parser.add_argument("--weights", default=os.environ.get("PI0_WEIGHTS", "lerobot/pi0_libero_finetuned_v044"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=20000)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--num-cameras", type=int, default=2)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--action-horizon", type=int, default=50)
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args()

    model = PI0Megakernel(
        args.weights,
        device_id=args.device_id,
        num_cameras=args.num_cameras,
        action_horizon=args.action_horizon,
        num_steps=args.num_steps,
    )
    if not args.no_warmup:
        model.warmup()

    app = create_app(model)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        model.close()


def _build_model_from_env():
    weights = os.environ.get("PI0_WEIGHTS") or os.environ.get("HF_MODEL") or "lerobot/pi0_libero_finetuned_v044"
    model = PI0Megakernel(
        weights,
        device_id=int(os.environ.get("TT_DEVICE_ID", "0")),
        num_cameras=int(os.environ.get("PI0_NUM_CAMERAS", "2")),
        action_horizon=int(os.environ.get("PI0_ACTION_HORIZON", "50")),
        num_steps=int(os.environ.get("PI0_NUM_STEPS", "10")),
    )
    model.warmup()
    return model


from tt_lerobot.megakernel.common import make_lazy_asgi_app as _make_lazy_asgi_app

app = _make_lazy_asgi_app("pi0-base-p150", _build_model_from_env, create_app)


if __name__ == "__main__":
    main()
