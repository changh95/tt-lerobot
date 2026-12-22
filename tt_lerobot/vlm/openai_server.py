"""OpenAI-compatible HTTP server wrapping ``Qwen3VLBlackholeEngine`` on Tenstorrent Blackhole.

Directly drives BOTH:
  - Unmodified ``lerobot-annotate --vlm.api_base=http://127.0.0.1:8000/v1 --vlm.auto_serve=false``
  - Unmodified ``lerobot-rollout --interactive=true --planner.api_base=http://127.0.0.1:8000/v1``
    (System 2 VLM Planner running concurrently on QuietBox 2 chip 2 alongside System 1
    ``tt-lerobot-policy-server`` on chip 0!)

Usage:
  source scripts/tt_env.sh 1chip 2
  tt-lerobot-vlm-server --model Qwen/Qwen3-VL-4B-Instruct --port 8000
"""

from __future__ import annotations

import argparse
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict
import uvicorn

from .qwen3_vl_engine import Qwen3VLBlackholeConfig, Qwen3VLBlackholeEngine


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "Qwen/Qwen3-VL-4B-Instruct"
    messages: List[Dict[str, Any]]
    max_tokens: Optional[int] = 512
    max_completion_tokens: Optional[int] = None
    temperature: Optional[float] = 0.0
    top_p: Optional[float] = 0.9
    chat_template_kwargs: Optional[Dict[str, Any]] = None
    extra_body: Optional[Dict[str, Any]] = None
    reasoning_effort: Optional[str] = None


def create_vlm_app(engine: Qwen3VLBlackholeEngine) -> FastAPI:
    app = FastAPI(title="tt-lerobot Blackhole VLM OpenAI Server")

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "model": engine.cfg.model_id}

    @app.get("/v1/models")
    def list_models() -> Dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": engine.cfg.model_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "tt-lerobot-blackhole",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest) -> Dict[str, Any]:
        max_tokens = req.max_completion_tokens or req.max_tokens or 512
        temperature = float(req.temperature if req.temperature is not None else 0.0)
        top_p = float(req.top_p if req.top_p is not None else 0.9)
        tmpl_kwargs = req.chat_template_kwargs
        if tmpl_kwargs is None and req.extra_body:
            tmpl_kwargs = req.extra_body.get("chat_template_kwargs")
        try:
            res = engine.generate_chat(
                messages=req.messages,
                max_new_tokens=int(max_tokens),
                temperature=temperature,
                top_p=top_p,
                chat_template_kwargs=tmpl_kwargs,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Blackhole VLM error: {e}") from e

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model or engine.cfg.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": res["text"]},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
            },
            "tt_metrics": {
                "prefill_ms": round(res["prefill_ms"], 1),
                "decode_tok_s": round(res["decode_tok_s"], 1),
                "total_ms": round(res["total_ms"], 1),
            },
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Blackhole Qwen3-VL OpenAI-compatible server for LeRobot")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max_seq_len", type=int, default=8192)
    parser.add_argument("--page_max_num_blocks", type=int, default=1024)
    parser.add_argument("--num_chips", type=int, choices=[1, 2], default=1, help="1 (single ASIC) or 2 (1x2 TP across a P300c board)")
    parser.add_argument("--no_trace", action="store_true")
    parser.add_argument("--no_on_device_sampling", action="store_true")
    parser.add_argument("--no_tt_vision", action="store_true")
    args = parser.parse_args()

    cfg = Qwen3VLBlackholeConfig(
        model_id=args.model,
        max_seq_len=args.max_seq_len,
        page_max_num_blocks=args.page_max_num_blocks,
        use_tt_vision=not args.no_tt_vision,
        enable_trace=not args.no_trace,
        on_device_sampling=not args.no_on_device_sampling,
        num_chips=args.num_chips,
    )
    engine = Qwen3VLBlackholeEngine(cfg)
    app = create_vlm_app(engine)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
