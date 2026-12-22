#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark prefill, per-token decode, and 35-token full-chunk latency across prompt buckets (32/64/128/224)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import ttnn

from tt_lerobot.megakernel.common import open_megakernel_device
from tt_lerobot.megakernel.pi0_fast import PI0FastMegakernel, PROMPT_BUCKETS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="lerobot/pi0fast-libero")
    ap.add_argument("--cameras", type=int, default=2)
    ap.add_argument("--dispatch", default="tensix")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--decode-steps", type=int, default=34, help="34 decode steps = 35 total tokens (LIBERO mean)")
    ap.add_argument(
        "--out-json",
        default="/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/pi0-fast-base-p150/preset_latencies.json",
    )
    args = ap.parse_args()

    dev = open_megakernel_device(0, dispatch=args.dispatch)
    try:
        mk = PI0FastMegakernel(
            dev, args.weights, num_cameras=args.cameras, dispatch=args.dispatch, prompt_buckets=PROMPT_BUCKETS
        )
        mk.warmup(PROMPT_BUCKETS)

        # Synthetic 224x224 inputs
        imgs = [torch.zeros(1, 3, 224, 224, dtype=torch.float32) for _ in range(args.cameras)]
        results = {
            "weights": args.weights,
            "cameras": args.cameras,
            "dispatch": mk.dispatch_mode,
            "grid": f"{mk.ncol}x10",
            "kernel_digest": mk.kernel_digest,
            "decode_steps_for_chunk": args.decode_steps,
            "presets": [],
        }

        for L in PROMPT_BUCKETS:
            n_real = min(L - 1, 24)
            toks = torch.full((1, n_real), 7071, dtype=torch.long)
            msks = torch.ones((1, n_real), dtype=torch.bool)
            bucket, ptv, bos_row = mk._write_prefill_inputs(imgs, toks, msks, L)

            # Warmup prefill
            for _ in range(5):
                ttnn.execute_trace(dev, mk._prefill_traces[bucket], cq_id=0, blocking=True)
            pre_lats = []
            for _ in range(args.iters):
                t0 = time.perf_counter()
                ttnn.execute_trace(dev, mk._prefill_traces[bucket], cq_id=0, blocking=True)
                h0 = ttnn.to_torch(mk.out_hidden).float().reshape(2048)
                _ = mk.lm_head.project_argmax(h0)
                pre_lats.append((time.perf_counter() - t0) * 1000.0)

            # Warmup decode at this bucket's ptv
            for s in range(3):
                mk._write_ctrl(4022, s, bos_row + 1 + s, ptv, bos_row)
                ttnn.execute_trace(dev, mk._decode_trace, cq_id=0, blocking=True)

            dec_tok_lats = []
            for s in range(args.iters):
                step = s % 32
                t0 = time.perf_counter()
                mk._write_ctrl(4022, step, bos_row + 1 + step, ptv, bos_row)
                ttnn.execute_trace(dev, mk._decode_trace, cq_id=0, blocking=True)
                hs = ttnn.to_torch(mk.out_hidden).float().reshape(2048)
                _ = mk.lm_head.project_argmax(hs)
                dec_tok_lats.append((time.perf_counter() - t0) * 1000.0)

            # Full-chunk latency (prefill + args.decode_steps decode steps)
            chunk_lats = []
            for _ in range(10):
                t0 = time.perf_counter()
                ttnn.execute_trace(dev, mk._prefill_traces[bucket], cq_id=0, blocking=True)
                h0 = ttnn.to_torch(mk.out_hidden).float().reshape(2048)
                tok = mk.lm_head.project_argmax(h0)
                for step in range(args.decode_steps):
                    mk._write_ctrl(tok, step, bos_row + 1 + step, ptv, bos_row)
                    ttnn.execute_trace(dev, mk._decode_trace, cq_id=0, blocking=True)
                    hs = ttnn.to_torch(mk.out_hidden).float().reshape(2048)
                    tok = mk.lm_head.project_argmax(hs)
                chunk_lats.append((time.perf_counter() - t0) * 1000.0)

            pa = np.asarray(pre_lats)
            da = np.asarray(dec_tok_lats)
            ca = np.asarray(chunk_lats)
            row = {
                "preset": f"c{args.cameras}_l{L}",
                "prompt_bucket": L,
                "ptv": ptv,
                "prefill_median_ms": round(float(np.median(pa)), 2),
                "prefill_p10_ms": round(float(np.percentile(pa, 10)), 2),
                "prefill_p90_ms": round(float(np.percentile(pa, 90)), 2),
                "decode_tok_median_ms": round(float(np.median(da)), 2),
                "decode_tok_p10_ms": round(float(np.percentile(da, 10)), 2),
                "decode_tok_p90_ms": round(float(np.percentile(da, 90)), 2),
                "chunk35_median_ms": round(float(np.median(ca)), 2),
                "chunk35_p10_ms": round(float(np.percentile(ca, 10)), 2),
                "chunk35_p90_ms": round(float(np.percentile(ca, 90)), 2),
            }
            results["presets"].append(row)
            print(
                f"[bench] c{args.cameras}_l{L:3d}: prefill={row['prefill_median_ms']:.2f}ms "
                f"(p10={row['prefill_p10_ms']:.2f}, p90={row['prefill_p90_ms']:.2f}) | "
                f"decode={row['decode_tok_median_ms']:.2f}ms/tok "
                f"(p10={row['decode_tok_p10_ms']:.2f}, p90={row['decode_tok_p90_ms']:.2f}) | "
                f"35-tok chunk={row['chunk35_median_ms']:.2f}ms",
                flush=True,
            )

        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2))
        print(f"[bench] Saved {out_p}", flush=True)
        mk.close()
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
