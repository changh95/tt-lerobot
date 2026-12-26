"""FastAPI HTTP server for ``changh95/xvla-base-p150`` on Tenstorrent Blackhole.

Usage:
  XVLA_WEIGHTS=lerobot/xvla-libero uvicorn tt_lerobot.megakernel.xvla.server:app --host 0.0.0.0 --port 20000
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

    images: List[str] = Field(..., description="Base64 PNG/JPEG camera images (cam0=agentview, cam1=wrist)")
    prompt: Optional[str] = Field(None, description="Natural-language task instruction")
    instruction: Optional[str] = Field(None, description="Alias for prompt")
    state: List[float] = Field(..., description="Robot proprioceptive state vector (8-D LIBERO or 20-D EE6D)")
    seed: Optional[int] = Field(0, description="Flow-matching noise seed")
    prompt_bucket: Optional[int] = Field(None, description="Optional prompt bucket in {32, 50, 64}")
    num_steps: Optional[int] = Field(None, description="Optional Euler step count override in 1..16")
    domain_id: Optional[int] = Field(None, description="Optional X-VLA domain_id override in 0..29")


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
    from tt_lerobot.megakernel.xvla.model import XVLAMegakernel

    weights = os.environ.get("XVLA_WEIGHTS") or os.environ.get("HF_MODEL") or "lerobot/xvla-libero"
    dispatch = os.environ.get("TT_MK_DISPATCH") or os.environ.get("PI05_DISPATCH") or "tensix"
    device_id = int(os.environ.get("TT_DEVICE_ID", "0"))
    num_steps = int(os.environ.get("XVLA_NUM_STEPS", "10"))
    buckets_s = os.environ.get("XVLA_PROMPT_BUCKETS", "50")
    buckets = tuple(int(x.strip()) for x in buckets_s.split(",") if x.strip())
    return XVLAMegakernel.from_pretrained(
        weights,
        device_id=device_id,
        dispatch=dispatch,
        prompt_buckets=buckets,
        num_steps=num_steps,
    )


@asynccontextmanager
async def lifespan(app_: FastAPI):
    st: _State = app_.state.xvla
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


app = FastAPI(title="X-VLA Persistent Megakernel on Blackhole", version="2.0.0", lifespan=lifespan)
app.state.xvla = _State()


@app.get("/health")
@app.get("/v1/health")
def health() -> Dict[str, Any]:
    st: _State = app.state.xvla
    status = "ok" if st.ready else ("error" if st.error else "starting")
    return {"status": status, "model": "xvla-base-p150", "error": st.error}


@app.get("/info")
def info() -> Dict[str, Any]:
    st: _State = app.state.xvla
    if st.model is None:
        return {"status": "starting" if not st.error else "error", "error": st.error}
    d = st.model.info()
    d["status"] = "ok" if st.ready else "starting"
    d["requests"] = st.requests
    return d


@app.post("/predict")
def predict(req: PredictRequest) -> Dict[str, Any]:
    st: _State = app.state.xvla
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
            out = st.model.predict(
                imgs,
                text,
                np.asarray(req.state, dtype=np.float32),
                seed=req.seed,
                prompt_bucket=req.prompt_bucket,
                num_steps=req.num_steps,
                domain_id=req.domain_id,
            )
            st.requests += 1
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "actions": out.actions_7d.tolist(),
        "actions_20d": out.actions_20d.tolist(),
        "prompt_bucket": out.prompt_bucket,
        "num_steps": out.num_steps,
        "domain_id": out.domain_id,
        "device_ms": round(out.device_ms, 3),
        "upload_ms": round(out.upload_ms, 3),
        "preprocess_ms": round(out.preprocess_ms, 3),
        "postprocess_ms": round(out.postprocess_ms, 3),
        "decode_ms": round(decode_ms, 3),
        "total_ms": round(out.total_ms + decode_ms, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="lerobot/xvla-libero")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=20000)
    ap.add_argument("--num-steps", type=int, default=10)
    ap.add_argument("--prompt-buckets", default="50")
    args = ap.parse_args()
    os.environ["XVLA_WEIGHTS"] = args.weights
    os.environ["XVLA_NUM_STEPS"] = str(args.num_steps)
    os.environ["XVLA_PROMPT_BUCKETS"] = args.prompt_buckets
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
