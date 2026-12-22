"""FastAPI HTTP server for ``changh95/lingbot-va-base-p150`` on Tenstorrent Blackhole.

Usage:
  python code/server/app.py --weights lerobot/lingbot_va_libero_long --port 20000
  # or via uvicorn:
  LVA_WEIGHTS=lerobot/lingbot_va_libero_long uvicorn code.server.app:app --host 0.0.0.0 --port 20000
"""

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

    images: List[str] = Field(..., description="Base64 PNG/JPEG camera images ([agentview, wrist])")
    prompt: Optional[str] = Field(None, description="Natural-language task instruction")
    instruction: Optional[str] = Field(None, description="Alias for prompt")
    state: Optional[List[float]] = Field(None, description="Optional robot state (unused by LingBot-VA visual world model)")
    seed: Optional[int] = Field(0, description="Flow-matching noise seed")
    reset: Optional[bool] = Field(False, description="Reset streaming KV-cache & causal VAE state before predicting")
    num_video_steps: Optional[int] = Field(None, description="Optional runtime video denoising steps override (1..25)")
    num_action_steps: Optional[int] = Field(None, description="Optional runtime action denoising steps override (1..50)")
    guidance_scale: Optional[float] = Field(None, description="Optional runtime video CFG guidance scale override")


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
    from tt_lerobot.megakernel.lingbot_va.model import LingBotVAMegakernel

    weights = os.environ.get("LVA_WEIGHTS") or os.environ.get("HF_MODEL") or "lerobot/lingbot_va_libero_long"
    dispatch = os.environ.get("TT_MK_DISPATCH") or os.environ.get("PI05_DISPATCH") or "tensix"
    device_id = int(os.environ.get("TT_DEVICE_ID", "0"))
    num_video_steps = int(os.environ.get("LVA_VIDEO_STEPS", "5"))
    num_action_steps = int(os.environ.get("LVA_ACTION_STEPS", "10"))
    guidance_scale = float(os.environ.get("LVA_GUIDANCE_SCALE", "5.0"))
    return LingBotVAMegakernel.from_pretrained(
        weights,
        device_id=device_id,
        dispatch=dispatch,
        num_video_steps=num_video_steps,
        num_action_steps=num_action_steps,
        guidance_scale=guidance_scale,
    )


@asynccontextmanager
async def lifespan(app_: FastAPI):
    st: _State = app_.state.lva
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


app = FastAPI(title="LingBot-VA Persistent Megakernel on Blackhole", version="1.0.0", lifespan=lifespan)
app.state.lva = _State()


@app.get("/health")
@app.get("/v1/health")
def health() -> Dict[str, Any]:
    st: _State = app.state.lva
    status = "ok" if st.ready else ("error" if st.error else "starting")
    return {"status": status, "model": "lingbot-va-base-p150", "error": st.error}


@app.get("/info")
def info() -> Dict[str, Any]:
    st: _State = app.state.lva
    if st.model is None:
        return {"status": "starting" if not st.error else "error", "error": st.error}
    d = st.model.info()
    d["status"] = "ok" if st.ready else "starting"
    d["requests"] = st.requests
    return d


@app.post("/reset")
def reset_state() -> Dict[str, Any]:
    st: _State = app.state.lva
    if not st.ready or st.model is None:
        raise HTTPException(status_code=503, detail=st.error or "model starting")
    with st.lock:
        st.model.reset()
    return {"status": "reset"}


@app.post("/predict")
def predict(req: PredictRequest) -> Dict[str, Any]:
    st: _State = app.state.lva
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
            if req.reset or st.model._first_chunk or (text and st.model._prompt != text):
                st.model.reset()
            if (
                req.num_video_steps is not None
                or req.num_action_steps is not None
                or req.guidance_scale is not None
            ):
                st.model.reconfigure_runtime(
                    num_video_steps=req.num_video_steps,
                    num_action_steps=req.num_action_steps,
                    guidance_scale=req.guidance_scale,
                )
            out = st.model.predict_chunk(images=imgs, instruction=text, seed=req.seed)
            st.requests += 1
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"inference failed: {type(exc).__name__}: {exc}") from exc

    return {
        "actions": out.actions.tolist(),
        "actions_normalized": out.actions_norm.tolist(),
        "prompt_bucket": 64,
        "num_video_steps": out.num_video_steps,
        "num_action_steps": out.num_action_steps,
        "frame_st_id": out.frame_st_id,
        "timing_ms": {
            "decode": round(decode_ms, 2),
            "vae": round(out.vae_ms, 2),
            "kv_commit": round(out.kv_commit_ms, 2),
            "video": round(out.video_ms, 2),
            "action": round(out.action_ms, 2),
            "inference": round(out.device_ms, 2),
            "total": round(decode_ms + out.total_ms, 2),
        },
    }


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Serve LingBot-VA persistent megakernel on Tenstorrent Blackhole")
    parser.add_argument("--weights", default="lerobot/lingbot_va_libero_long")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=20000)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--dispatch", default=os.environ.get("PI05_DISPATCH", "tensix"))
    parser.add_argument("--video-steps", type=int, default=5)
    parser.add_argument("--action-steps", type=int, default=10)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    args = parser.parse_args()
    os.environ["LVA_WEIGHTS"] = args.weights
    os.environ["TT_DEVICE_ID"] = str(args.device_id)
    os.environ["TT_MK_DISPATCH"] = args.dispatch
    os.environ["LVA_VIDEO_STEPS"] = str(args.video_steps)
    os.environ["LVA_ACTION_STEPS"] = str(args.action_steps)
    os.environ["LVA_GUIDANCE_SCALE"] = str(args.guidance_scale)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
