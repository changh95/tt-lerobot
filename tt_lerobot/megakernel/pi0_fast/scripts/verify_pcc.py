#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Verify Stage 1 (VISION) + Stage 2 (PREFIX) + Stage 3 (FAST_DECODE) PCC, tokens & actions vs PyTorch."""

from __future__ import annotations

import os
import time

import numpy as np
import torch
import ttnn

from tt_lerobot.megakernel.common import open_megakernel_device
from tt_lerobot.megakernel.pi0_fast import PI0FastPolicyRunner


def main() -> None:
    os.environ["MUJOCO_GL"] = "egl"
    from lerobot.policies.pi0_fast import PI0FastConfig, PI0FastPolicy
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle

    # 1. Grab real LIBERO-Spatial obs (task 0, init 0)
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(0)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(1000)
    env.reset()
    obs = env.set_init_state(suite.get_task_init_states(0)[0])
    for _ in range(10):
        obs, _, _, _ = env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]))
    env.close()

    agent_rgb = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist_rgb = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    state = np.concatenate(
        [obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]
    ).astype(np.float32)
    instruction = str(task.language)

    # 2. Run Blackhole 3-stage megakernel (VISION + PREFIX + FAST_DECODE)
    dev = open_megakernel_device(0, dispatch="tensix")
    try:
        t0 = time.perf_counter()
        runner = PI0FastPolicyRunner(
            dev, "lerobot/pi0fast-libero", num_cameras=2, dispatch="tensix", prompt_buckets=(64,)
        )
        print(f"[verify] Runner init (weight load + arena upload): {time.perf_counter() - t0:.2f}s", flush=True)
        t1 = time.perf_counter()
        runner.warmup([64])
        print(f"[verify] Warmup (compile + Metal trace capture): {time.perf_counter() - t1:.2f}s", flush=True)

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

        # Warm run + timed runs
        for r_idx in range(3):
            gen_ids, info = runner.megakernel.generate_tokens(
                imgs, toks, msks, max_decoding_steps=64, temperature=0.0, return_hiddens=(r_idx == 2)
            )
            print(
                f"[verify] Run {r_idx}: n_tokens={info['n_tokens']} prefill={info['prefill_ms']:.2f}ms "
                f"decode={info['decode_ms']:.2f}ms ({info['per_token_ms']:.2f}ms/tok) "
                f"device={info['device_ms']:.2f}ms total={info['total_ms']:.2f}ms",
                flush=True,
            )

        print("[verify] TT generated ids:", gen_ids, flush=True)
        print("[verify] TT tokens:", runner.text_tokenizer.convert_ids_to_tokens(gen_ids), flush=True)
        tt_norm = runner.detokenize_actions(gen_ids)
        tt_chunk = runner.postprocessor(tt_norm).detach().cpu().float()
        tt_hiddens = [h * runner.megakernel.lm_head.final_g for h in info["hiddens"]]
        runner.close()
    finally:
        ttnn.close_device(dev)

    # 3. Compare against PyTorch PI0FastPolicy (2-cam exact same inputs)
    cfg = PI0FastConfig.from_pretrained("lerobot/pi0fast-libero")
    cfg.device = "cpu"
    cfg.compile_model = False
    cfg.trust_remote_code = True
    policy = PI0FastPolicy.from_pretrained("lerobot/pi0fast-libero", config=cfg, trust_remote_code=True)
    policy.eval()

    n_valid = int(msks.sum().item())
    pt_toks = policy.model.sample_actions_fast_kv_cache(
        imgs, [torch.ones(1, dtype=torch.bool)] * 2, toks[:, :n_valid], msks[:, :n_valid], max_decoding_steps=64
    )
    nz = (pt_toks[0] != 0).nonzero().squeeze(-1)
    pt_ids = pt_toks[0, : int(nz[-1].item()) + 1].tolist()
    pt_chunk = runner.postprocessor(policy.detokenize_actions(pt_toks, 10, 7)[0]).detach().cpu().float()

    print("[verify] PT generated ids:", pt_ids, flush=True)
    n_min = min(len(gen_ids), len(pt_ids))
    n_match = sum(1 for a, b in zip(gen_ids[:n_min], pt_ids[:n_min]) if a == b)
    chunk_pcc = float(torch.corrcoef(torch.stack([tt_chunk.reshape(-1), pt_chunk.reshape(-1)]))[0, 1])
    chunk_mae = float((tt_chunk - pt_chunk).abs().mean())
    chunk_max = float((tt_chunk - pt_chunk).abs().max())
    print(f"[verify] Token exact match: {n_match}/{len(pt_ids)} (len TT={len(gen_ids)} vs PT={len(pt_ids)})", flush=True)
    print(f"[verify] Action chunk [10, 7]: PCC={chunk_pcc:.6f}, MAE={chunk_mae:.5f}, MaxErr={chunk_max:.5f}", flush=True)
    print("[verify] TT chunk[:3]:\n", tt_chunk[:3])
    print("[verify] PT chunk[:3]:\n", pt_chunk[:3])


if __name__ == "__main__":
    main()
