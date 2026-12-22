# SPDX-License-Identifier: Apache-2.0
"""FastAPI HTTP server for ``fastwam-base-p150`` (Tenstorrent Blackhole modular persistent megakernel).

Start directly:
    python code/server/app.py --weights lerobot/fastwam_libero_uncond_2cam224 --port 20000
or via uvicorn:
    uvicorn tt_lerobot.megakernel.fastwam.server.app:app --host 0.0.0.0 --port 20000 --lifespan on

Endpoints:
    GET  /           Route summary
    GET  /health     {"status": "ok" | "starting" | "error"}
    GET  /v1/health  Alias for /health
    GET  /info       Compiled preset geometry, runtime defaults, kernel digest, trace count
    GET  /v1/models  Model card descriptor
    POST /predict    2 base64 RGB cameras + 8-dim state + prompt/instruction -> [32, 7] robot action chunk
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

# Allow running directly as `python code/server/app.py` from an extracted HF package
_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
for _p in (str(_CODE_ROOT), str(_CODE_ROOT.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from tt_lerobot.megakernel.fastwam import (
        ACTION_DIM,
        ACTION_HORIZON,
        DEFAULT_DEMO_WEIGHTS_REPO,
        DEFAULT_INFERENCE_SEED,
        DEFAULT_INSTRUCTION,
        DEFAULT_NUM_STEPS,
        DEFAULT_SIGMA_SHIFT,
        FastWAMMegakernelModel,
        PROPRIO_DIM,
        fastwam_kernel_digest,
    )
except ImportError:
    from fastwam import (  # type: ignore[no-redef]
        ACTION_DIM,
        ACTION_HORIZON,
        DEFAULT_DEMO_WEIGHTS_REPO,
        DEFAULT_INSTRUCTION,
        DEFAULT_NUM_STEPS,
        DEFAULT_SIGMA_SHIFT,
        FastWAMMegakernelModel,
        PROPRIO_DIM,
        fastwam_kernel_digest,
    )
    DEFAULT_INFERENCE_SEED = 42


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    images: List[str] = Field(
        ...,
        min_length=2,
        max_length=2,
        description="2 base64-encoded PNG/JPEG RGB images [agentview, wrist]",
    )
    state: Optional[List[float]] = Field(
        None,
        description="8-dim robot proprio state [eef_pos(3), axis_angle(3), gripper_qpos(2)] (defaults to zeros)",
    )
    prompt: Optional[str] = Field(None, description="Natural language task instruction")
    instruction: Optional[str] = Field(None, description="Alias for prompt")
    seed: Optional[int] = Field(DEFAULT_INFERENCE_SEED, description="Deterministic noise seed")
    num_steps: Optional[int] = Field(None, ge=1, le=16, description="Runtime Euler integration steps (1..16)")
    sigma_shift: Optional[float] = Field(None, gt=0.0, description="Runtime flow-matching sigma shift (default 5.0)")
    postprocess: bool = Field(True, description="Apply exact LeRobot FastWAM postprocessor (unnorm + gripper toggle)")


def _decode_image_b64(b64_str: str) -> np.ndarray:
    if "," in b64_str and b64_str.lstrip().startswith("data:"):
        b64_str = b64_str.split(",", 1)[1]
    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.array(img, dtype=np.uint8, copy=True)


class _ServerState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.status: str = "starting"
        self.error: Optional[str] = None
        self.model: Optional[FastWAMMegakernelModel] = None
        self.warmup_ms: Optional[float] = None


STATE = _ServerState()


def _init_model() -> None:
    try:
        weights = os.environ.get("FASTWAM_WEIGHTS") or os.environ.get("HF_MODEL") or DEFAULT_DEMO_WEIGHTS_REPO
        dispatch = (
            os.environ.get("FASTWAM_DISPATCH")
            or os.environ.get("TT_MK_DISPATCH")
            or os.environ.get("PI05_DISPATCH")
            or "tensix"
        )
        device_id = int(os.environ.get("TT_DEVICE_ID", "0"))
        num_steps = int(os.environ.get("FASTWAM_NUM_STEPS", str(DEFAULT_NUM_STEPS)))
        sigma_shift = float(os.environ.get("FASTWAM_SIGMA_SHIFT", str(DEFAULT_SIGMA_SHIFT)))
        use_trace = os.environ.get("FASTWAM_NO_TRACE", "0") != "1"

        model = FastWAMMegakernelModel(
            weights,
            device_id=device_id,
            dispatch=dispatch,
            default_num_steps=num_steps,
            default_sigma_shift=sigma_shift,
            use_trace=use_trace,
        )
        # Warm default Metal trace + host UMT5 text cache before marking healthy
        z = np.zeros((224, 224, 3), dtype=np.uint8)
        s0 = np.zeros((PROPRIO_DIM,), dtype=np.float32)
        model.predict_chunk(z, z, s0, DEFAULT_INSTRUCTION, num_steps=num_steps, sigma_shift=sigma_shift, seed=0)
        w1 = model.predict_chunk(z, z, s0, DEFAULT_INSTRUCTION, num_steps=num_steps, sigma_shift=sigma_shift, seed=0)
        STATE.model = model
        STATE.warmup_ms = round(float(w1["device_ms"]), 2)
        STATE.status = "ok"
    except Exception as exc:
        STATE.status = "error"
        STATE.error = f"{type(exc).__name__}: {exc}"
        raise


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _init_model()
    try:
        yield
    finally:
        with STATE.lock:
            if STATE.model is not None:
                STATE.model.close()
                STATE.model = None


app = FastAPI(title="fastwam-base-p150", version="1.0.0", lifespan=lifespan)


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "model": "fastwam-base-p150",
        "routes": ["GET /health", "GET /v1/health", "GET /info", "GET /v1/models", "POST /predict"],
        "kernel_digest": fastwam_kernel_digest(),
    }


@app.get("/health")
@app.get("/v1/health")
def health() -> Dict[str, Any]:
    return {"status": STATE.status, "error": STATE.error}


@app.get("/v1/models")
def v1_models() -> Dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": "fastwam-base-p150", "object": "model", "owned_by": "changh95"}],
    }


@app.get("/info")
def info() -> Dict[str, Any]:
    if STATE.model is None:
        raise HTTPException(status_code=503, detail=f"Model not ready (status={STATE.status}, error={STATE.error})")
    meta = STATE.model.metadata()
    meta["model"] = "fastwam-base-p150"
    meta["warmup_device_ms"] = STATE.warmup_ms
    meta["cameras"] = ["observation.images.image (agentview)", "observation.images.image2 (wrist)"]
    meta["state_dim"] = PROPRIO_DIM
    meta["chunk_shape"] = [ACTION_HORIZON, ACTION_DIM]
    meta["stages"] = [
        "VAE_ENC (2D-collapsed Wan2.2 VAE Encoder + fused quant/std/patchify -> 98 x 3072)",
        "VIDEO_PREFILL (Proprio + TextEmb + 30L Action Cross-KV + 30L Wan2.2-5B Video DiT)",
        "ACTION_LOOP (30L ActionDiT x runtime N Euler steps, L1-resident residual, 8-bank bfp8)",
    ]
    return meta


@app.post("/predict")
def predict(req: PredictRequest) -> Dict[str, Any]:
    if STATE.model is None:
        raise HTTPException(status_code=503, detail=f"Model not ready (status={STATE.status})")

    t0 = time.perf_counter()
    try:
        img0 = _decode_image_b64(req.images[0])
        img1 = _decode_image_b64(req.images[1])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {type(exc).__name__}: {exc}") from exc
    decode_ms = (time.perf_counter() - t0) * 1e3

    if req.state is None:
        state_vec = np.zeros((PROPRIO_DIM,), dtype=np.float32)
    else:
        if len(req.state) != PROPRIO_DIM:
            raise HTTPException(status_code=400, detail=f"Expected state length {PROPRIO_DIM}, got {len(req.state)}")
        state_vec = np.asarray(req.state, dtype=np.float32)

    instruction = req.prompt if req.prompt is not None else req.instruction
    with STATE.lock:
        try:
            res = STATE.model.predict_chunk(
                img0,
                img1,
                state_vec,
                instruction,
                num_steps=req.num_steps,
                sigma_shift=req.sigma_shift,
                seed=req.seed,
                postprocess=req.postprocess,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"inference failed: {type(exc).__name__}: {exc}") from exc

    total_ms = (time.perf_counter() - t0) * 1e3
    return {
        "actions": res["actions"].tolist(),
        "actions_normalized": res["actions_norm"][:, :ACTION_DIM].tolist(),
        "normalized": not req.postprocess,
        "chunk_shape": list(res["actions"].shape),
        "num_steps": res["num_steps"],
        "sigma_shift": res["sigma_shift"],
        "timing_ms": {
            "decode": round(decode_ms, 2),
            "preprocess": round(res["preprocess_ms"], 2),
            "text": round(res["text_ms"], 2),
            "inference": round(res["device_ms"], 2),
            "e2e_model": round(res["e2e_ms"], 2),
            "total": round(total_ms, 2),
        },
    }


def main() -> None:
    import uvicorn

    p = argparse.ArgumentParser(description="Start FastWAM Blackhole FastAPI server.")
    p.add_argument("--weights", type=str, default=os.environ.get("FASTWAM_WEIGHTS", DEFAULT_DEMO_WEIGHTS_REPO))
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=20000)
    p.add_argument("--device-id", type=int, default=int(os.environ.get("TT_DEVICE_ID", "0")))
    p.add_argument("--dispatch", type=str, default=os.environ.get("FASTWAM_DISPATCH", os.environ.get("PI05_DISPATCH", "tensix")))
    p.add_argument("--num-steps", type=int, default=int(os.environ.get("FASTWAM_NUM_STEPS", str(DEFAULT_NUM_STEPS))))
    p.add_argument("--sigma-shift", type=float, default=float(os.environ.get("FASTWAM_SIGMA_SHIFT", str(DEFAULT_SIGMA_SHIFT))))
    p.add_argument("--no-trace", action="store_true")
    args = p.parse_args()

    os.environ["FASTWAM_WEIGHTS"] = args.weights
    os.environ["TT_DEVICE_ID"] = str(args.device_id)
    os.environ["FASTWAM_DISPATCH"] = args.dispatch
    os.environ["FASTWAM_NUM_STEPS"] = str(args.num_steps)
    os.environ["FASTWAM_SIGMA_SHIFT"] = str(args.sigma_shift)
    if args.no_trace:
        os.environ["FASTWAM_NO_TRACE"] = "1"

    uvicorn.run(app, host=args.host, port=args.port, lifespan="on")


if __name__ == "__main__":
    main()
