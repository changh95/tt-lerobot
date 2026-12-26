# SPDX-License-Identifier: Apache-2.0
"""FastAPI HTTP server for ``changh95/vla-jepa-base-p150`` (8-bank bfp8 persistent Blackhole megakernel).

Usage:
  python code/server/app.py --weights lerobot/VLA-JEPA-LIBERO --port 20000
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

_CODE_ROOT = str(Path(__file__).resolve().parents[1])
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)

import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    images: List[str] = Field(..., description="Base64 PNG/JPEG RGB camera images [agentview, wrist]")
    prompt: Optional[str] = Field(None, description="Natural-language task instruction")
    instruction: Optional[str] = Field(None, description="Alias for prompt")
    state: Optional[List[float]] = Field(None, description="Robot state vector (8 floats for LIBERO, omit for Pretrain)")
    seed: Optional[int] = Field(0, description="Flow-matching noise seed")
    prompt_bucket: Optional[int] = Field(None, description="Optional prompt bucket override (224/256/288/320)")
    num_steps: Optional[int] = Field(None, ge=1, le=16, description="Runtime Euler steps (1..16, zero trace recapture)")
    postprocess: bool = Field(True, description="Apply exact LeRobot VLA-JEPA postprocessor")


class _State:
    def __init__(self) -> None:
        self.model: Any = None
        self.ready: bool = False
        self.error: Optional[str] = None
        self.lock = threading.Lock()
        self.requests: int = 0


def _decode_b64_rgb(b64_str: str) -> np.ndarray:
    if "," in b64_str and b64_str.lstrip().startswith("data:"):
        b64_str = b64_str.split(",", 1)[1]
    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _build_model_from_env():
    from tt_lerobot.megakernel.vla_jepa.model import VLAJEPAMegakernel

    weights = os.environ.get("VLA_JEPA_WEIGHTS") or os.environ.get("HF_MODEL") or "lerobot/VLA-JEPA-LIBERO"
    dispatch = os.environ.get("TT_MK_DISPATCH") or os.environ.get("PI05_DISPATCH") or "tensix"
    device_id = int(os.environ.get("TT_DEVICE_ID", "0"))
    num_steps = int(os.environ.get("VLA_JEPA_NUM_STEPS", "4"))
    return VLAJEPAMegakernel.from_pretrained(
        weights,
        device_id=device_id,
        dispatch=dispatch,
        num_steps=num_steps,
    )


@asynccontextmanager
async def lifespan(app_: FastAPI):
    st: _State = app_.state.vla_jepa
    try:
        st.model = _build_model_from_env()
        st.ready = True
    except BaseException as exc:
        st.error = f"{type(exc).__name__}: {exc}"
        raise
    try:
        yield
    finally:
        st.ready = False
        with st.lock:
            if st.model is not None:
                st.model.close()
                st.model = None


app = FastAPI(title="VLA-JEPA Persistent bfp8 Megakernel on Blackhole", version="2.0.0", lifespan=lifespan)
app.state.vla_jepa = _State()


@app.get("/health")
@app.get("/v1/health")
def health() -> Dict[str, Any]:
    st: _State = app.state.vla_jepa
    status = "ok" if st.ready else ("error" if st.error else "starting")
    return {"status": status, "model": "vla-jepa-base-p150", "error": st.error}


@app.get("/info")
def info() -> Dict[str, Any]:
    st: _State = app.state.vla_jepa
    if st.model is None:
        return {"status": "starting" if not st.error else "error", "error": st.error}
    d = st.model.info()
    d["status"] = "ok" if st.ready else "starting"
    d["requests"] = st.requests
    return d


@app.post("/predict")
def predict(req: PredictRequest) -> Dict[str, Any]:
    st: _State = app.state.vla_jepa
    if not st.ready or st.model is None:
        raise HTTPException(status_code=503, detail=st.error or "model starting")
    text = req.instruction if req.instruction is not None else req.prompt
    t0 = time.perf_counter()
    try:
        imgs = [_decode_b64_rgb(b) for b in req.images]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image base64: {exc}") from exc
    decode_ms = (time.perf_counter() - t0) * 1e3
    try:
        with st.lock:
            out = st.model.predict(
                imgs,
                text,
                np.asarray(req.state, dtype=np.float32) if req.state is not None else None,
                seed=req.seed,
                prompt_bucket=req.prompt_bucket,
                num_steps=req.num_steps,
                postprocess=req.postprocess,
            )
            st.requests += 1
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"inference failed: {type(exc).__name__}: {exc}") from exc

    return {
        "actions": out.actions.tolist(),
        "actions_normalized": out.actions_norm.tolist(),
        "prompt_bucket": out.prompt_bucket,
        "num_tokens": out.num_tokens,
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


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Serve VLA-JEPA persistent bfp8 megakernel on Blackhole")
    parser.add_argument("--weights", default="lerobot/VLA-JEPA-LIBERO")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=20000)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--dispatch", default=os.environ.get("PI05_DISPATCH", "tensix"))
    parser.add_argument("--num-steps", type=int, default=4)
    args = parser.parse_args()
    os.environ["VLA_JEPA_WEIGHTS"] = args.weights
    os.environ["TT_DEVICE_ID"] = str(args.device_id)
    os.environ["TT_MK_DISPATCH"] = args.dispatch
    os.environ["VLA_JEPA_NUM_STEPS"] = str(args.num_steps)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
