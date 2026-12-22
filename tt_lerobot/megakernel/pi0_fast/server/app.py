#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""FastAPI inference server for ``pi0-fast-base-p150`` on Tenstorrent Blackhole.

Endpoints (matching ``changh95/pi05-base-p150``):
  - ``GET /health``    — server readiness & device profile
  - ``GET /info``      — compiled vs runtime parameters, preset geometry, and kernel digest
  - ``GET /v1/models`` — OpenAI-shaped catalog stub
  - ``POST /predict``  — accepts ``{images: [base64...], prompt?: str, tokens?: [int...], state?: [float...],
                         prompt_bucket?: int, max_decoding_steps?: int, temperature?: float}``
                         and returns ``{actions, tokens, prompt_bucket, timing_ms}``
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
import torch
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

from tt_lerobot.megakernel.common import open_megakernel_device, resolve_dispatch_profile
from tt_lerobot.megakernel.pi0_fast import PI0FastPolicyRunner, PROMPT_BUCKETS


class PredictRequest(BaseModel):
    images: List[str] = Field(..., description="Base64-encoded PNG/JPEG RGB images (one per camera)")
    prompt: Optional[str] = Field(default=None, description="Language task instruction")
    tokens: Optional[List[int]] = Field(default=None, description="Pre-tokenized PaliGemma token IDs (bypasses tokenizer)")
    state: Optional[List[float]] = Field(default=None, description="Raw proprioceptive state vector (optional)")
    prompt_bucket: Optional[int] = Field(default=None, description="Optional prompt bucket override (32/64/128/224)")
    max_decoding_steps: Optional[int] = Field(default=None, description="Max FAST autoregressive decode steps (<= 256)")
    temperature: float = Field(default=0.0, ge=0.0, description="Sampling temperature (0.0 = greedy)")
    seed: Optional[int] = Field(default=None, description="Optional RNG seed when temperature > 0")


class _ServerState:
    def __init__(self) -> None:
        self.device: Any = None
        self.runner: Optional[PI0FastPolicyRunner] = None
        self.ready: bool = False
        self.lock = threading.Lock()
        self.weights_repo: str = os.environ.get("PI0_FAST_WEIGHTS", "lerobot/pi0fast-libero")
        self.num_cameras: int = int(os.environ.get("PI0_FAST_NUM_IMAGES", "2"))
        self.dispatch: str = os.environ.get("PI05_DISPATCH", os.environ.get("TT_MK_DISPATCH", "tensix"))
        self.max_decoding_steps: int = int(os.environ.get("PI0_FAST_MAX_DECODE", "96"))
        self.device_id: int = int(os.environ.get("TT_DEVICE_ID", "0"))
        self.warmup_ms: float = 0.0


STATE = _ServerState()


def _decode_image_b64(b64_str: str) -> np.ndarray:
    try:
        raw = base64.b64decode(b64_str)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return np.array(img, dtype=np.uint8, copy=True)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {e}") from e


@asynccontextmanager
async def lifespan(_app: FastAPI):
    print(f"[pi0_fast server] Opening Blackhole device {STATE.device_id} (dispatch={STATE.dispatch})...", flush=True)
    STATE.device = open_megakernel_device(STATE.device_id, dispatch=STATE.dispatch)
    try:
        print(f"[pi0_fast server] Loading weights & arenas from {STATE.weights_repo}...", flush=True)
        STATE.runner = PI0FastPolicyRunner(
            STATE.device,
            STATE.weights_repo,
            num_cameras=STATE.num_cameras,
            dispatch=STATE.dispatch,
            max_decoding_steps=STATE.max_decoding_steps,
            prompt_buckets=PROMPT_BUCKETS,
        )
        print("[pi0_fast server] Warming up: compiling & capturing 32/64/128/224 prompt buckets + FAST_DECODE trace...", flush=True)
        t0 = time.perf_counter()
        STATE.runner.warmup(PROMPT_BUCKETS)
        STATE.warmup_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        STATE.ready = True
        print(f"[pi0_fast server] Warmup complete in {STATE.warmup_ms:.1f} ms — READY.", flush=True)
        yield
    finally:
        STATE.ready = False
        if STATE.runner is not None:
            STATE.runner.close()
            STATE.runner = None
        if STATE.device is not None:
            import ttnn

            ttnn.close_device(STATE.device)
            STATE.device = None


app = FastAPI(title="pi0-fast-base-p150 Blackhole Megakernel Server", lifespan=lifespan)


@app.get("/health")
def health() -> Dict[str, Any]:
    prof, disp, gx = resolve_dispatch_profile(STATE.dispatch)
    return {
        "status": "ok" if STATE.ready else "starting",
        "model": "pi0-fast-base-p150",
        "device": f"blackhole-{prof} ({gx}x10, dispatch={disp})",
    }


@app.get("/v1/models")
def v1_models() -> Dict[str, Any]:
    return {"object": "list", "data": [{"id": "pi0-fast-base-p150", "object": "model"}]}


@app.get("/info")
def info() -> Dict[str, Any]:
    if not STATE.ready or STATE.runner is None:
        raise HTTPException(status_code=503, detail="Server still starting")
    mk = STATE.runner.megakernel
    return {
        "model": "pi0-fast-base-p150",
        "weights_repo": STATE.weights_repo,
        "task": "robotics-vla-autoregressive-fast",
        "hardware": f"Tenstorrent Blackhole ({mk.ncol}x10 {mk.profile_name} worker grid)",
        "megakernel": {
            "stages": ["VISION (27L SigLIP + projector)", "PREFIX (18L Gemma-2B + final RMSNorm)", "FAST_DECODE (18L KV-cache 1-token)"],
            "kernel_digest": mk.kernel_digest,
            "dispatch": mk.dispatch_mode,
            "grid": [mk.ncol, 10],
            "num_cameras": mk.num_cameras,
            "prompt_buckets": list(PROMPT_BUCKETS),
            "max_decoding_steps": STATE.max_decoding_steps,
            "action_horizon": STATE.runner.action_horizon,
            "action_dim": STATE.runner.action_dim,
            "warmup_ms": STATE.warmup_ms,
        },
    }


@app.post("/predict")
def predict(req: PredictRequest) -> Dict[str, Any]:
    if not STATE.ready or STATE.runner is None:
        raise HTTPException(status_code=503, detail="Server still starting")
    if len(req.images) != STATE.num_cameras:
        raise HTTPException(
            status_code=400, detail=f"Expected exactly {STATE.num_cameras} images, got {len(req.images)}"
        )
    if req.prompt is None and req.tokens is None:
        raise HTTPException(status_code=400, detail="Provide either 'prompt' or 'tokens'")

    t_all0 = time.perf_counter()
    rgbs = [_decode_image_b64(b) for b in req.images]
    runner = STATE.runner
    mk = runner.megakernel

    if req.seed is not None:
        torch.manual_seed(int(req.seed))

    t_pre0 = time.perf_counter()
    imgs = runner.preprocess_images_rgb_uint8(rgbs)
    if req.tokens is not None:
        toks = torch.tensor(req.tokens, dtype=torch.long).reshape(1, -1)
        msks = (toks != 0).bool()
    else:
        state_vec = (
            np.asarray(req.state, dtype=np.float32)
            if req.state is not None
            else np.zeros(8, dtype=np.float32)
        )
        raw_batch = {
            "observation.images.image": torch.from_numpy(rgbs[0]).permute(2, 0, 1).float() / 255.0,
            "observation.images.image2": torch.from_numpy(rgbs[min(1, len(rgbs) - 1)]).permute(2, 0, 1).float() / 255.0,
            "observation.state": torch.from_numpy(state_vec),
            "task": str(req.prompt),
        }
        batch = runner.preprocessor(raw_batch)
        toks = batch["observation.language.tokens"]
        msks = batch["observation.language.attention_mask"]
    prep_ms = (time.perf_counter() - t_pre0) * 1000.0

    max_steps = req.max_decoding_steps if req.max_decoding_steps is not None else STATE.max_decoding_steps
    with STATE.lock:
        try:
            gen_ids, tinfo = mk.generate_tokens(
                imgs,
                toks,
                msks,
                max_decoding_steps=int(max_steps),
                temperature=float(req.temperature),
                prompt_bucket=req.prompt_bucket,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e)) from e

    norm_actions = runner.detokenize_actions(gen_ids)
    unnorm = runner.postprocessor(norm_actions)
    actions_np = unnorm.detach().cpu().numpy() if hasattr(unnorm, "detach") else np.asarray(unnorm)
    total_ms = (time.perf_counter() - t_all0) * 1000.0

    return {
        "actions": actions_np.tolist(),
        "normalized": False,
        "action_horizon": runner.action_horizon,
        "action_dim": runner.action_dim,
        "tokens": gen_ids,
        "num_generated_tokens": len(gen_ids),
        "prompt_bucket": tinfo["prompt_bucket"],
        "timing_ms": {
            "preprocess": round(prep_ms, 2),
            "prefill": round(tinfo["prefill_ms"], 2),
            "decode": round(tinfo["decode_ms"], 2),
            "per_token": round(tinfo["per_token_ms"], 2),
            "inference": round(tinfo["device_ms"], 2),
            "total": round(total_ms, 2),
        },
    }


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=STATE.weights_repo)
    ap.add_argument("--cameras", type=int, default=STATE.num_cameras)
    ap.add_argument("--dispatch", default=STATE.dispatch)
    ap.add_argument("--max-decode", type=int, default=STATE.max_decoding_steps)
    ap.add_argument("--device-id", type=int, default=STATE.device_id)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=20000)
    args = ap.parse_args()

    STATE.weights_repo = args.weights
    STATE.num_cameras = args.cameras
    STATE.dispatch = args.dispatch
    STATE.max_decoding_steps = args.max_decode
    STATE.device_id = args.device_id

    uvicorn.run(app, host=args.host, port=args.port, lifespan="on")


if __name__ == "__main__":
    main()
