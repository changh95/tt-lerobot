# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""FastAPI inference server for the FineART-VLA persistent Blackhole megakernel (ZERO UMD at import)."""

import base64
import io
from typing import Any, Dict, List, Optional

import numpy as np


def _decode_image_b64(b64_str: str) -> np.ndarray:
    from PIL import Image

    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def create_app(model: Any):
    """Build FastAPI app exposing ``/health``, ``/info``, ``/predict``, ``/subtask``, and ``/hierarchical``."""
    from fastapi import FastAPI
    from pydantic import BaseModel

    app = FastAPI(title="FineART-VLA Blackhole Persistent Megakernel Server", version="0.7.1")

    class PredictRequest(BaseModel):
        images_b64: List[str]
        subtask: str
        state: List[float]
        num_steps: Optional[int] = None
        seed: Optional[int] = 0
        prompt_bucket: Optional[int] = None

    class SubtaskRequest(BaseModel):
        images_b64: List[str]
        task: str
        max_new_tokens: int = 32
        min_new_tokens: int = 0
        temperature: float = 0.0
        top_p: float = 1.0
        suppress_loc_tokens: bool = True
        prompt_bucket: Optional[int] = None

    class HierarchicalRequest(BaseModel):
        images_b64: List[str]
        task: str
        state: List[float]
        replan_subtask: bool = True
        cached_subtask: Optional[str] = None
        max_new_tokens: int = 32
        suppress_loc_tokens: bool = True
        num_steps: Optional[int] = None
        seed: Optional[int] = 0

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "model": "fineart-vla-p150"}

    @app.get("/info")
    def info() -> Dict[str, Any]:
        return model.info()

    @app.post("/predict")
    def predict(req: PredictRequest) -> Dict[str, Any]:
        imgs = [_decode_image_b64(s) for s in req.images_b64]
        actions, info = model.predict_actions(
            imgs,
            req.subtask,
            req.state,
            seed=req.seed,
            num_steps=req.num_steps,
            prompt_bucket=req.prompt_bucket,
        )
        return {
            "actions": actions.tolist(),
            "shape": list(actions.shape),
            "info": info,
            "timing_ms": {
                "inference": info.get("device_ms"),
                "total": info.get("e2e_ms", info.get("total_ms")),
            },
        }

    @app.post("/subtask")
    def subtask(req: SubtaskRequest) -> Dict[str, Any]:
        imgs = [_decode_image_b64(s) for s in req.images_b64]
        text, token_ids, info = model.generate_subtask(
            imgs,
            req.task,
            max_new_tokens=req.max_new_tokens,
            min_new_tokens=req.min_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            suppress_loc_tokens=req.suppress_loc_tokens,
            prompt_bucket=req.prompt_bucket,
        )
        return {
            "subtask": text,
            "token_ids": token_ids,
            "info": info,
        }

    @app.post("/hierarchical")
    def hierarchical(req: HierarchicalRequest) -> Dict[str, Any]:
        imgs = [_decode_image_b64(s) for s in req.images_b64]
        res = model.predict_hierarchical(
            imgs,
            req.task,
            req.state,
            replan_subtask=req.replan_subtask,
            cached_subtask=req.cached_subtask,
            max_new_tokens=req.max_new_tokens,
            suppress_loc_tokens=req.suppress_loc_tokens,
            num_steps=req.num_steps,
            seed=req.seed,
        )
        return {
            "task": res["task"],
            "subtask": res["subtask"],
            "subtask_ids": res["subtask_ids"],
            "actions": res["actions"].tolist(),
            "shape": list(res["actions"].shape),
            "system2_info": res["system2_info"],
            "system1_info": res["system1_info"],
            "total_ms": res["total_ms"],
        }

    return app


def main() -> None:
    import argparse

    import uvicorn

    from .model import FineARTVLAMegakernel

    ap = argparse.ArgumentParser(description="FineART-VLA Blackhole Persistent Megakernel FastAPI Server")
    ap.add_argument("--weights", default="lerobot/FineART-VLA-subtask-midtrained")
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--lm-head-dtype", default="bfp8", choices=["bf16", "bfp8"])
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    model = FineARTVLAMegakernel.from_pretrained(
        args.weights,
        device_id=args.device_id,
        lm_head_dtype=args.lm_head_dtype,
    )
    model.warmup()
    app = create_app(model)
    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        model.close()


def _build_model_from_env():
    import os
    from .model import FineARTVLAMegakernel

    weights = (
        os.environ.get("FINEART_WEIGHTS")
        or os.environ.get("HF_MODEL")
        or "lerobot/FineART-VLA-subtask-midtrained"
    )
    model = FineARTVLAMegakernel.from_pretrained(
        weights,
        device_id=int(os.environ.get("TT_DEVICE_ID", "0")),
        lm_head_dtype=os.environ.get("FINEART_LM_HEAD_DTYPE", "bfp8"),
    )
    model.warmup()
    return model


from tt_lerobot.megakernel.common import make_lazy_asgi_app as _make_lazy_asgi_app

app = _make_lazy_asgi_app("fineart-vla-base-p150", _build_model_from_env, create_app)


if __name__ == "__main__":
    main()
