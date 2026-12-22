#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Closed-loop LIBERO-Spatial MuJoCo demo & benchmark for ``pi0_fast`` Blackhole megakernel."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import ttnn

from tt_lerobot.megakernel.common import open_megakernel_device
from tt_lerobot.megakernel.libero_demo import run_libero_spatial_closed_loop_demo
from tt_lerobot.megakernel.pi0_fast import PI0FastPolicyRunner


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="lerobot/pi0fast-libero")
    ap.add_argument("--dispatch", default="tensix")
    ap.add_argument("--tasks", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--record-tasks", default="0,3,5,7")
    ap.add_argument("--max-steps", type=int, default=220)
    ap.add_argument("--n-action-steps", type=int, default=10)
    ap.add_argument("--max-decoding-steps", type=int, default=96)
    ap.add_argument(
        "--out-dir",
        default="/home/ttuser/experiments/tt-lerobot/outputs/hf_packages/pi0-fast-base-p150/demo",
    )
    args = ap.parse_args()

    os.environ["MUJOCO_GL"] = "egl"
    task_ids = [int(x) for x in args.tasks.split(",") if x.strip()]
    record_ids = [int(x) for x in args.record_tasks.split(",") if x.strip()]

    dev = open_megakernel_device(0, dispatch=args.dispatch)
    try:
        t0 = time.perf_counter()
        runner = PI0FastPolicyRunner(
            dev,
            args.weights,
            num_cameras=2,
            dispatch=args.dispatch,
            max_decoding_steps=args.max_decoding_steps,
            prompt_buckets=(32, 64, 128, 224),
        )
        print(f"[libero_demo] Loaded weights & arenas in {time.perf_counter() - t0:.2f}s", flush=True)
        t1 = time.perf_counter()
        runner.warmup((32, 64, 128, 224))
        print(f"[libero_demo] Compiled & captured all 4 prompt buckets + FAST_DECODE trace in {time.perf_counter() - t1:.2f}s", flush=True)

        mk = runner.megakernel
        backend_stamp = (
            f"tt-blackhole:tt_lerobot.megakernel.pi0_fast.PI0FastMegakernel"
            f"[profile={mk.profile_name},dispatch={mk.dispatch_mode},grid={mk.ncol}x10,"
            f"cameras=2,buckets=32/64/128/224,digest={mk.kernel_digest}]"
        )

        token_counts = []
        per_tok_ms = []
        prefill_ms = []

        def predict_fn(obs_dict):
            agent_rgb = obs_dict["agentview_rgb"]
            wrist_rgb = obs_dict["wrist_rgb"]
            import numpy as np
            import torch

            state = np.asarray(obs_dict["state"], dtype=np.float32)
            instruction = str(obs_dict["instruction"])
            raw_batch = {
                "observation.images.image": torch.from_numpy(agent_rgb).permute(2, 0, 1).float() / 255.0,
                "observation.images.image2": torch.from_numpy(wrist_rgb).permute(2, 0, 1).float() / 255.0,
                "observation.state": torch.from_numpy(state),
                "task": instruction,
            }
            batch = runner.preprocessor(raw_batch)
            imgs = runner.preprocess_images_rgb_uint8([agent_rgb, wrist_rgb])
            toks = batch["observation.language.tokens"]
            msks = batch["observation.language.attention_mask"]
            gen_ids, info = mk.generate_tokens(
                imgs, toks, msks, max_decoding_steps=args.max_decoding_steps, temperature=0.0
            )
            token_counts.append(int(info["n_tokens"]))
            per_tok_ms.append(float(info["per_token_ms"]))
            prefill_ms.append(float(info["prefill_ms"]))
            norm_actions = runner.detokenize_actions(gen_ids)
            unnorm = runner.postprocessor(norm_actions)
            chunk_np = unnorm.detach().cpu().numpy().astype(np.float32) if hasattr(unnorm, "detach") else np.asarray(unnorm, dtype=np.float32)
            return chunk_np, float(info["device_ms"])

        manifest = run_libero_spatial_closed_loop_demo(
            model_slug="pi0_fast",
            model_display="Pi-0-FAST",
            weights_repo=args.weights,
            backend_stamp=backend_stamp,
            predict_chunk_fn=predict_fn,
            output_demo_dir=args.out_dir,
            task_ids=task_ids,
            episodes_per_task=args.episodes,
            n_action_steps=args.n_action_steps,
            max_steps=args.max_steps,
            record_task_ids=record_ids,
        )
        import numpy as np

        manifest["kernel_digest"] = mk.kernel_digest
        manifest["mean_tokens_per_chunk"] = round(float(np.mean(token_counts)), 2) if token_counts else 0.0
        manifest["median_tokens_per_chunk"] = round(float(np.median(token_counts)), 1) if token_counts else 0.0
        manifest["prefill_ms_median"] = round(float(np.median(prefill_ms[2:] if len(prefill_ms) > 4 else prefill_ms)), 2)
        manifest["decode_per_token_ms_median"] = round(float(np.median(per_tok_ms[2:] if len(per_tok_ms) > 4 else per_tok_ms)), 2)
        (Path(args.out_dir) / "manifest.json").write_text(json.dumps(manifest, indent=2))

        print(
            f"\n[SUMMARY] LIBERO-Spatial: {manifest['n_success']}/{manifest['n_episodes']} "
            f"({manifest['success_rate_pct']:.1f}%, CI95={manifest['wilson_ci95_pct']}) | "
            f"median={manifest['infer_ms_median']:.2f}ms (p10={manifest['infer_ms_p10']:.2f}, p90={manifest['infer_ms_p90']:.2f}) | "
            f"prefill={manifest['prefill_ms_median']:.2f}ms, decode={manifest['decode_per_token_ms_median']:.2f}ms/tok, "
            f"mean_toks={manifest['mean_tokens_per_chunk']:.1f}",
            flush=True,
        )
        runner.close()
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
