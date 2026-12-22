# SPDX-License-Identifier: Apache-2.0
"""FastAPI HTTP server for ``lawam-base-p150`` (Tenstorrent Blackhole modular persistent megakernel).

Start directly:
    python code/server/app.py --weights jialei02/lawam-libero-sft-lerobot --port 20000
or via uvicorn:
    uvicorn tt_lerobot.megakernel.lawam.server.app:app --host 0.0.0.0 --port 20000 --lifespan on

Endpoints:
    GET  /           Route summary
    GET  /health     {"status": "ok" | "starting" | "error"}
    GET  /v1/health  Alias for /health
    GET  /info       Compiled preset geometry, runtime defaults, kernel digest, trace count
    GET  /v1/models  Model card descriptor
    POST /predict    2 base64 RGB cameras + prompt/instruction -> [8, 7] robot action chunk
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
    from tt_lerobot.megakernel.lawam import (
        DEFAULT_BUCKETS,
        DEFAULT_DEMO_WEIGHTS_REPO,
        DEFAULT_EMBODIMENT_ID,
        DEFAULT_NUM_STEPS,
        LaWAMMegakernelModel,
        lawam_kernel_digest,
    )
except ImportError:
    from lawam import (  # type: ignore[no-redef]
        DEFAULT_BUCKETS,
        DEFAULT_DEMO_WEIGHTS_REPO,
        DEFAULT_EMBODIMENT_ID,
        DEFAULT_NUM_STEPS,
        LaWAMMegakernelModel,
        lawam_kernel_digest,
    )


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    images: List[str] = Field(..., min_length=2, max_length=2, description="2 base64-encoded PNG/JPEG RGB images [agentview, wrist]")
    prompt: Optional[str] = Field(None, description="Natural language task instruction")
    instruction: Optional[str] = Field(None, description="Alias for prompt")
    state: Optional[List[float]] = Field(None, description="Optional robot state vector (ignored by LaWAM flow_use_state=False)")
    seed: Optional[int] = Field(0, description="Deterministic noise seed")
    num_steps: Optional[int] = Field(None, ge=1, le=16, description="Runtime Euler integration steps (1..16)")
    embodiment_id: Optional[int] = Field(None, ge=0, le=31, description="Runtime embodiment id (0..31)")
    prompt_bucket: Optional[int] = Field(None, description="Optional explicit prompt bucket (224, 256, 288, 320)")
    postprocess: bool = Field(True, description="Apply exact LeRobot LaWAM postprocessor (unnorm + gripper binarise)")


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
        self.model: Optional[LaWAMMegakernelModel] = None
        self.warmup_ms: Optional[float] = None


STATE = _ServerState()


def _init_model() -> None:
    try:
        weights = os.environ.get("LAWAM_WEIGHTS") or os.environ.get("HF_MODEL") or DEFAULT_DEMO_WEIGHTS_REPO
        dispatch = os.environ.get("LAWAM_DISPATCH") or os.environ.get("TT_MK_DISPATCH") or os.environ.get("PI05_DISPATCH") or "tensix"
        device_id = int(os.environ.get("TT_DEVICE_ID", "0"))
        num_steps = int(os.environ.get("LAWAM_NUM_STEPS", str(DEFAULT_NUM_STEPS)))
        embodiment_id = int(os.environ.get("LAWAM_EMBODIMENT_ID", str(DEFAULT_EMBODIMENT_ID)))
        use_trace = os.environ.get("LAWAM_NO_TRACE", "0") != "1"

        model = LaWAMMegakernelModel(
            weights,
            device_id=device_id,
            dispatch=dispatch,
            buckets=DEFAULT_BUCKETS,
            default_num_steps=num_steps,
            default_embodiment_id=embodiment_id,
            use_trace=use_trace,
        )
        # Warm default bucket 224 trace before marking healthy
        z = np.zeros((256, 256, 3), dtype=np.uint8)
        w0 = model.predict_chunk(z, z, "pick up the black bowl and place it on the plate", num_steps=num_steps, seed=0)
        w1 = model.predict_chunk(z, z, "pick up the black bowl and place it on the plate", num_steps=num_steps, seed=0)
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


app = FastAPI(title="lawam-base-p150", version="1.0.0", lifespan=lifespan)


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "model": "lawam-base-p150",
        "routes": ["GET /health", "GET /v1/health", "GET /info", "GET /v1/models", "POST /predict"],
        "kernel_digest": lawam_kernel_digest(),
    }


@app.get("/health")
@app.get("/v1/health")
def health() -> Dict[str, Any]:
    return {"status": STATE.status, "error": STATE.error}


@app.get("/v1/models")
def v1_models() -> Dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": "lawam-base-p150", "object": "model", "owned_by": "changh95"}],
    }


@app.get("/info")
def info() -> Dict[str, Any]:
    if STATE.model is None:
        raise HTTPException(status_code=503, detail=f"Model not ready (status={STATE.status}, error={STATE.error})")
    meta = STATE.model.metadata()
    meta["model"] = "lawam-base-p150"
    meta["warmup_device_ms"] = STATE.warmup_ms
    meta["cameras"] = ["agentview_rgb", "wrist_rgb"]
    meta["chunk_shape"] = [8, 7]
    meta["stages"] = [
        "VISION (Qwen3-VL-2B 24L ViT + DeepStack)",
        "PREFIX (Qwen3-VL-2B 16L LM + final RMSNorm)",
        "DINOV3 (DINOv3 ViT-B/16 11L)",
        "LAM_DECODER (VLMToLAMQFormer + 12L AdaLN LAMDecoderV2)",
        "DIT_PREP (enc_vlm + 8 cross-attention K/V)",
        "DIT_LOOP (16L AlternateVLDiT x N Euler steps)",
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

    instruction = req.prompt if req.prompt is not None else req.instruction
    with STATE.lock:
        try:
            res = STATE.model.predict_chunk(
                img0,
                img1,
                instruction,
                num_steps=req.num_steps,
                embodiment_id=req.embodiment_id,
                prompt_bucket=req.prompt_bucket,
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
        "actions_normalized": res["actions_norm"][:, :7].tolist(),
        "normalized": not req.postprocess,
        "chunk_shape": list(res["actions"].shape),
        "prompt_bucket": res["prompt_bucket"],
        "real_len": res["real_len"],
        "num_steps": res["num_steps"],
        "embodiment_id": res["embodiment_id"],
        "timing_ms": {
            "decode": round(decode_ms, 2),
            "inference": round(res["device_ms"], 2),
            "e2e_model": round(res["e2e_ms"], 2),
            "total": round(total_ms, 2),
        },
    }


def main() -> None:
    import uvicorn

    p = argparse.ArgumentParser(description="Start LaWAM Blackhole FastAPI server.")
    p.add_argument("--weights", type=str, default=os.environ.get("LAWAM_WEIGHTS", DEFAULT_DEMO_WEIGHTS_REPO))
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=20000)
    p.add_argument("--dispatch", type=str, default=os.environ.get("PI05_DISPATCH", "tensix"))
    p.add_argument("--num-steps", type=int, default=DEFAULT_NUM_STEPS)
    p.add_argument("--embodiment-id", type=int, default=DEFAULT_EMBODIMENT_ID)
    p.add_argument("--device-id", type=int, default=0)
    args = p.parse_args()

    os.environ["LAWAM_WEIGHTS"] = args.weights
    os.environ["LAWAM_DISPATCH"] = args.dispatch
    os.environ["LAWAM_NUM_STEPS"] = str(args.num_steps)
    os.environ["LAWAM_EMBODIMENT_ID"] = str(args.embodiment_id)
    os.environ["TT_DEVICE_ID"] = str(args.device_id)

    uvicorn.run(app, host=args.host, port=args.port, lifespan="on")


if __name__ == "__main__":
    main()
