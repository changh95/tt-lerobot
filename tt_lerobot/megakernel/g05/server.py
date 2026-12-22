"""FastAPI HTTP server for ``changh95/g05-base-p150`` on Tenstorrent Blackhole.

Usage:
  python code/server/app.py --weights lerobot/g05_libero --port 20000
  # or via uvicorn:
  G05_WEIGHTS=lerobot/g05_libero uvicorn code.server.app:app --host 0.0.0.0 --port 20000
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

    images: List[str] = Field(
        ...,
        description="Base64 PNG/JPEG camera images (observation.images.image=agentview, observation.images.wrist_image=wrist)",
    )
    prompt: Optional[str] = Field(None, description="Natural-language task instruction")
    instruction: Optional[str] = Field(None, description="Alias for prompt")
    state: List[float] = Field(..., description="Robot proprioceptive state vector (7 or 8 dims for LIBERO)")
    seed: Optional[int] = Field(0, description="Flow-matching noise seed")
    prompt_bucket: Optional[int] = Field(None, description="Optional prompt bucket override in {64, 96, 128}")
    num_steps: Optional[int] = Field(None, description="Optional Euler step count override in 1..16")


class _State:
    def __init__(self) -> None:
        self.model: Any = None
        self.ready: bool = False
        self.error: Optional[str] = None
        self.lock = threading.Lock()
        self.requests: int = 0


def _decode_b64_rgb(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _build_model_from_env():
    from tt_lerobot.megakernel.g05.model import G05Megakernel

    weights = os.environ.get("G05_WEIGHTS") or os.environ.get("HF_MODEL") or "lerobot/g05_libero"
    dispatch = os.environ.get("TT_MK_DISPATCH") or os.environ.get("PI05_DISPATCH") or "tensix"
    device_id = int(os.environ.get("TT_DEVICE_ID", "0"))
    num_steps = int(os.environ.get("G05_NUM_STEPS", "10"))
    return G05Megakernel.from_pretrained(
        weights,
        device_id=device_id,
        dispatch=dispatch,
        num_steps=num_steps,
    )


@asynccontextmanager
async def lifespan(app_: FastAPI):
    st: _State = app_.state.g05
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


app = FastAPI(title="OpenGalaxea G0.5 Persistent Megakernel on Blackhole", version="1.0.0", lifespan=lifespan)
app.state.g05 = _State()


@app.get("/health")
@app.get("/v1/health")
def health() -> Dict[str, Any]:
    st: _State = app.state.g05
    status = "ok" if st.ready else ("error" if st.error else "starting")
    return {"status": status, "model": "g05-base-p150", "error": st.error}


@app.get("/info")
def info() -> Dict[str, Any]:
    st: _State = app.state.g05
    if st.model is None:
        return {"status": "starting" if not st.error else "error", "error": st.error}
    d = st.model.info()
    d["status"] = "ok" if st.ready else "starting"
    d["requests"] = st.requests
    return d


@app.post("/predict")
def predict(req: PredictRequest) -> Dict[str, Any]:
    st: _State = app.state.g05
    if not st.ready or st.model is None:
        raise HTTPException(status_code=503, detail=st.error or "model starting")
    text = req.instruction if req.instruction is not None else (req.prompt or "")
    t0 = time.perf_counter()
    try:
        imgs = [_decode_b64_rgb(b) for b in req.images]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image base64: {exc}") from exc
    decode_ms = (time.perf_counter() - t0) * 1e3
    try:
        with st.lock:
            if req.num_steps is not None and int(req.num_steps) != st.model.num_steps:
                st.model.reconfigure_runtime_steps(int(req.num_steps))
            out = st.model.predict(
                imgs,
                text,
                np.asarray(req.state, dtype=np.float32),
                seed=req.seed,
                prompt_bucket=req.prompt_bucket,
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
        "num_steps": out.num_steps,
        "timing_ms": {
            "decode": round(decode_ms, 2),
            "preprocess": round(out.preprocess_ms, 2),
            "upload": round(out.upload_ms, 2),
            "inference": round(out.device_ms, 2),
            "total": round(decode_ms + out.total_ms, 2),
        },
    }


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Serve OpenGalaxea G0.5 persistent megakernel on Tenstorrent Blackhole")
    parser.add_argument("--weights", default="lerobot/g05_libero")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=20000)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--dispatch", default=os.environ.get("PI05_DISPATCH", "tensix"))
    parser.add_argument("--num-steps", type=int, default=10)
    args = parser.parse_args()
    os.environ["G05_WEIGHTS"] = args.weights
    os.environ["TT_DEVICE_ID"] = str(args.device_id)
    os.environ["TT_MK_DISPATCH"] = args.dispatch
    os.environ["G05_NUM_STEPS"] = str(args.num_steps)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
