#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark prefill, per-token decode, and unified 35-token full-chunk latency across prompt buckets (32/64/128/224)."""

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
from tt_lerobot.megakernel.pi0_fast import dec_geometry as D


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="lerobot/pi0fast-libero")
    ap.add_argument("--cameras", type=int, default=2)
    ap.add_argument("--dispatch", default="tensix")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--decode-steps", type=int, default=34, help="34 decode steps = 35 total tokens (LIBERO mean)")
    ap.add_argument(
        "--out-json",
        default="/tmp/opt_pi0_fast_chip1/preset_latencies.json",
    )
    args = ap.parse_args()

    dev = open_megakernel_device(0, dispatch=args.dispatch)
    try:
        mk = PI0FastMegakernel(
            dev, args.weights, num_cameras=args.cameras, dispatch=args.dispatch, prompt_buckets=PROMPT_BUCKETS
        )
        mk.warmup(PROMPT_BUCKETS)

        imgs = torch.zeros(args.cameras, 3, 224, 224, dtype=torch.bfloat16)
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

            # 1. Prefill trace latency
            for _ in range(3):
                ttnn.execute_trace(dev, mk._prefill_traces[bucket], cq_id=0, blocking=True)
            pre_lats = []
            for _ in range(args.iters):
                t0 = time.perf_counter()
                ttnn.execute_trace(dev, mk._prefill_traces[bucket], cq_id=0, blocking=True)
                pre_lats.append((time.perf_counter() - t0) * 1000.0)

            # 2. Persistent on-device multi-step decode latency (per-token sustained over 34 steps, no EOS stop)
            mk._write_ctrl(
                4022, 0, bos_row, ptv, bos_row,
                max_steps=args.decode_steps,
                mode=D.MODE_LOOP_LMHEAD,
            )
            for _ in range(2):
                ttnn.execute_trace(dev, mk._decode_trace, cq_id=0, blocking=True)
            dec_tok_lats = []
            for _ in range(10):
                t0 = time.perf_counter()
                ttnn.execute_trace(dev, mk._decode_trace, cq_id=0, blocking=True)
                _ = ttnn.to_torch(mk.dec_tensors.out_tokens)
                dec_tok_lats.append(((time.perf_counter() - t0) * 1000.0) / float(args.decode_steps))

            # 3. Unified 1-trace 35-token full-chunk latency (VISION + PREFIX + tok_0 + 34 decode steps)
            mk._write_ctrl(
                mk.bos_token_id, 0, bos_row, ptv, bos_row,
                max_steps=args.decode_steps + 1,
                mode=(D.MODE_INIT_LMHEAD | D.MODE_LOOP_LMHEAD),
            )
            for _ in range(2):
                ttnn.execute_trace(dev, mk._full_traces[bucket], cq_id=0, blocking=True)
            chunk_lats = []
            for _ in range(10):
                t0 = time.perf_counter()
                ttnn.execute_trace(dev, mk._full_traces[bucket], cq_id=0, blocking=True)
                _ = ttnn.to_torch(mk.dec_tensors.out_tokens)
                chunk_lats.append((time.perf_counter() - t0) * 1000.0)

            pa = np.asarray(pre_lats)
            da = np.asarray(dec_tok_lats)
            ca = np.asarray(chunk_lats)
            dec_med = float(np.median(da))
            gbps = (2.10567168 + 0.00851968) / (dec_med / 1000.0)
            row = {
                "preset": f"c{args.cameras}_l{L}",
                "prompt_bucket": L,
                "ptv": ptv,
                "prefill_median_ms": round(float(np.median(pa)), 2),
                "prefill_p10_ms": round(float(np.percentile(pa, 10)), 2),
                "prefill_p90_ms": round(float(np.percentile(pa, 90)), 2),
                "decode_tok_median_ms": round(dec_med, 2),
                "decode_tok_p10_ms": round(float(np.percentile(da, 10)), 2),
                "decode_tok_p90_ms": round(float(np.percentile(da, 90)), 2),
                "decode_effective_gbps": round(gbps, 1),
                "chunk35_median_ms": round(float(np.median(ca)), 2),
                "chunk35_p10_ms": round(float(np.percentile(ca, 10)), 2),
                "chunk35_p90_ms": round(float(np.percentile(ca, 90)), 2),
            }
            results["presets"].append(row)
            print(
                f"[bench] c{args.cameras}_l{L:3d}: prefill={row['prefill_median_ms']:.2f}ms "
                f"(p10={row['prefill_p10_ms']:.2f}, p90={row['prefill_p90_ms']:.2f}) | "
                f"decode={row['decode_tok_median_ms']:.2f}ms/tok ({row['decode_effective_gbps']:.1f} GB/s) | "
                f"35-tok chunk={row['chunk35_median_ms']:.2f}ms (p10={row['chunk35_p10_ms']:.2f}, p90={row['chunk35_p90_ms']:.2f})",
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
