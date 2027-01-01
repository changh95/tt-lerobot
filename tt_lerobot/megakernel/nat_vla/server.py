"""FastAPI HTTP server for ``nat_vla`` (``ahad-j/nat-vla-450m``) persistent megakernel on Blackhole.

Usage:
  python -m tt_lerobot.megakernel.nat_vla.server --weights ahad-j/nat-vla-450m --port 20003
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    images: List[str] = Field(..., description="Base64 PNG/JPEG RGB camera images (2 cameras)")
    prompt: Optional[str] = Field(None, description="Natural-language task instruction")
    instruction: Optional[str] = Field(None, description="Alias for prompt")
    state: Optional[List[float]] = Field(None, description="Optional robot proprioceptive state vector")
    setup: Optional[str] = Field(None, description="Optional robot setup description override")
    control_mode: Optional[str] = Field(None, description="Optional control mode override")
    action_dim: Optional[int] = Field(None, description="Optional action dimension (default 7)")
    prompt_bucket: Optional[int] = Field(None, description="Optional prompt bucket override in {64, 128, 256}")
    max_new_tokens: Optional[int] = Field(None, description="Optional NAT token count override (default 14)")
    seed: Optional[int] = Field(None, description="Optional seed for API compatibility (NAT-VLA decode is deterministic greedy)")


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
    from tt_lerobot.megakernel.nat_vla import config as C
    from tt_lerobot.megakernel.nat_vla.model import NATVLAMegakernel

    weights = os.environ.get("NAT_VLA_WEIGHTS") or os.environ.get("HF_MODEL") or C.DEFAULT_VLM_REPO
    tok_weights = os.environ.get("NAT_VLA_TOKENIZER") or C.DEFAULT_TOKENIZER_REPO
    dispatch = os.environ.get("TT_MK_DISPATCH") or os.environ.get("PI05_DISPATCH") or "tensix"
    device_id = int(os.environ.get("TT_DEVICE_ID", "0"))
    bf16_decode = os.environ.get("NAT_VLA_BF16_DECODE", "1") != "0"
    return NATVLAMegakernel.from_pretrained(
        weights,
        tokenizer_repo_or_dir=tok_weights,
        device_id=device_id,
        dispatch=dispatch,
        bf16_decode=bf16_decode,
    )


def create_app(model: Any = None) -> FastAPI:
    """Create a FastAPI app optionally bound to a pre-initialized ``NATVLAMegakernel`` instance."""

    @asynccontextmanager
    async def lifespan(app_: FastAPI):
        st: _State = app_.state.nat_vla
        owns_model = False
        if st.model is None:
            try:
                st.model = _build_model_from_env()
                st.ready = True
                owns_model = True
            except BaseException as exc:
                st.error = f"{type(exc).__name__}: {exc}"
                raise
        try:
            yield
        finally:
            if owns_model:
                st.ready = False
                with st.lock:
                    if st.model is not None:
                        st.model.close()
                        st.model = None

    app_ = FastAPI(title="NAT-VLA Persistent Megakernel on Blackhole", version="1.0.0", lifespan=lifespan)
    st = _State()
    if model is not None:
        st.model = model
        st.ready = True
    app_.state.nat_vla = st

    @app_.get("/health")
    @app_.get("/v1/health")
    def health() -> Dict[str, Any]:
        s: _State = app_.state.nat_vla
        status = "ok" if s.ready else ("error" if s.error else "starting")
        return {"status": status, "model": "nat-vla-450m", "error": s.error}

    @app_.get("/info")
    def info() -> Dict[str, Any]:
        s: _State = app_.state.nat_vla
        if s.model is None:
            return {"status": "starting" if not s.error else "error", "error": s.error}
        d = s.model.info()
        d["status"] = "ok" if s.ready else "starting"
        d["requests"] = s.requests
        return d

    @app_.post("/predict")
    def predict(req: PredictRequest) -> Dict[str, Any]:
        s: _State = app_.state.nat_vla
        if not s.ready or s.model is None:
            raise HTTPException(status_code=503, detail=s.error or "model starting")
        text = req.instruction if req.instruction is not None else (req.prompt or "")
        t0 = time.perf_counter()
        try:
            imgs = [_decode_b64_rgb(b) for b in req.images]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image base64: {exc}") from exc
        decode_ms = (time.perf_counter() - t0) * 1e3
        st_arr = np.asarray(req.state, dtype=np.float32) if req.state is not None else None
        try:
            with s.lock:
                out = s.model.predict(
                    imgs,
                    text,
                    st_arr,
                    setup=req.setup,
                    control_mode=req.control_mode,
                    action_dim=req.action_dim,
                    prompt_bucket=req.prompt_bucket,
                    max_new_tokens=req.max_new_tokens,
                )
                s.requests += 1
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"inference failed: {type(exc).__name__}: {exc}") from exc

        return {
            "actions": out.actions.tolist(),
            "nat_tokens": out.nat_tokens,
            "vlm_tokens": out.vlm_tokens,
            "prompt_bucket": out.prompt_bucket,
            "valid_len": out.valid_len,
            "timing_ms": {
                "decode_img": round(decode_ms, 2),
                "preprocess": round(out.preprocess_ms, 2),
                "upload": round(out.upload_ms, 2),
                "device": round(out.device_ms, 2),
                "detokenize": round(out.detok_ms, 2),
                "total": round(decode_ms + out.total_ms, 2),
            },
        }

    return app_


app = create_app()


def main() -> None:
    import uvicorn
    from tt_lerobot.megakernel.nat_vla import config as C

    parser = argparse.ArgumentParser(description="Serve NAT-VLA persistent megakernel on Tenstorrent Blackhole")
    parser.add_argument("--weights", default=C.DEFAULT_VLM_REPO)
    parser.add_argument("--tokenizer", default=C.DEFAULT_TOKENIZER_REPO)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=20003)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--dispatch", default=os.environ.get("TT_MK_DISPATCH", "tensix"))
    parser.add_argument("--bfp8-decode", action="store_true")
    args = parser.parse_args()
    os.environ["NAT_VLA_WEIGHTS"] = args.weights
    os.environ["NAT_VLA_TOKENIZER"] = args.tokenizer
    os.environ["TT_DEVICE_ID"] = str(args.device_id)
    os.environ["TT_MK_DISPATCH"] = args.dispatch
    os.environ["NAT_VLA_BF16_DECODE"] = "0" if args.bfp8_decode else "1"
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
