"""Track 3 Blackhole verification suite: On-device SigLIP, tt-pi-0.5 adapter, and PushT sim eval.

Runs on Tenstorrent Blackhole (Chip 0):
  1. ``test_siglip_blackhole_parity_and_speedup``:
     - Verifies Blackhole ``ttnn`` SmolVLA SigLIP (512×512 + 4×4 pixel-shuffle connector)
       and π0.5 SigLIP-SO400M (224×224 + PaliGemma multimodal projector) on real camera
       frames, asserting PCC >= 0.999 and >= 10x speedup vs PyTorch CPU.
     - Measures end-to-end SmolVLA inference latency with ``use_tt_vision=False`` vs
       ``use_tt_vision=True`` on the same open ``ttml`` mesh device (asserting >= 2.5x e2e
       speedup and action PCC >= 0.9995).
  2. ``test_pi05_megakernel_adapter_and_policy_runner``:
     - Verifies ``TTPI05MegakernelAdapter`` (``changh95/tt-pi-0.5`` pluggable adapter),
       dynamic ``TT_PI05_BACKEND`` resolution, ``RTC mode='trained'`` hard-prefix
       extraction & fallback routing, and end-to-end ``load_tt_deployment(...,
       engine='megakernel')`` through unmodified LeRobot ``PolicyRunner``.
  3. ``test_blackhole_closed_loop_sim_eval_pusht``:
     - Runs unmodified ``lerobot.scripts.lerobot_eval.eval_policy_all`` via
       ``tt-lerobot-eval`` on Blackhole Chip 0 driving our 4-chip Blackhole-trained
       ``outputs/smolvla_pusht_4chip/pretrained_model`` in live headless ``gym_pusht/PushT-v0``,
       verifying ``eval_info.json``, finite rollout rewards, and rendered MP4 video.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.tt

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOLVLA_PUSHT_CKPT = REPO_ROOT / "outputs" / "smolvla_pusht_4chip" / "pretrained_model"
PI05_RTC_CKPT = REPO_ROOT / "outputs" / "pi05_so101_4chip_lora_rtc" / "pretrained_model"


def _run_on_chip(chip_id: int, code: str, timeout: int = 300) -> dict:
    cmd = (
        f"export SDL_VIDEODRIVER=dummy && "
        f"source {REPO_ROOT}/scripts/tt_env.sh 1chip {chip_id} && "
        f"source {REPO_ROOT}/.venv/bin/activate && "
        f"python -"
    )
    proc = subprocess.run(
        ["bash", "-lc", cmd],
        input=code,
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Chip {chip_id} subprocess failed (rc={proc.returncode}):\n"
            f"--- STDOUT ---\n{proc.stdout[-4000:]}\n--- STDERR ---\n{proc.stderr[-4000:]}"
        )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:") :])
    raise AssertionError(f"No RESULT_JSON line found.\nSTDOUT tail:\n{proc.stdout[-2000:]}")


@pytest.mark.tt
def test_siglip_blackhole_parity_and_speedup() -> None:
    code = textwrap.dedent(
        """
        import copy, json, time
        import numpy as np
        import torch
        import ttml
        from lerobot.datasets import LeRobotDataset
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from tt_lerobot.models.siglip_ttnn import SigLIPVisionTTNN
        from tt_lerobot.serve.engines import attach_tt_inference

        ds = LeRobotDataset("lerobot/svla_so101_pickplace", episodes=[0])
        f0 = ds[0]["observation.images.up"].float()
        f1 = ds[100]["observation.images.up"].float()
        pair = torch.stack([f0, f1], dim=0)
        imgs_512 = torch.nn.functional.interpolate(pair, size=(512, 512), mode="bilinear", align_corners=False) * 2.0 - 1.0
        imgs_224 = torch.nn.functional.interpolate(pair, size=(224, 224), mode="bilinear", align_corners=False) * 2.0 - 1.0

        ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
        try:
            # --- 1. SmolVLA SigLIP (2x 512x512 + 4x4 pixel-shuffle connector) ---
            smol = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").to("cpu").eval()
            t0 = time.perf_counter()
            with torch.no_grad():
                ref_smol = smol.model.vlm_with_expert.embed_image(imgs_512).float()
            cpu_smol_ms = (time.perf_counter() - t0) * 1000.0

            tt_smol_vis = SigLIPVisionTTNN.from_smolvla_policy(smol)
            _ = tt_smol_vis(imgs_512)  # warmup
            t0 = time.perf_counter()
            for _ in range(5):
                out_smol = tt_smol_vis(imgs_512)
            tt_smol_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
            smol_vis_pcc = float(torch.corrcoef(torch.stack([ref_smol.flatten(), out_smol.flatten()]))[0, 1])

            # --- 2. End-to-end SmolVLA latency: CPU SigLIP vs Blackhole ttnn SigLIP ---
            fixed_noise = torch.randn(1, 50, 32, generator=torch.Generator().manual_seed(7))
            state = torch.zeros(1, 32)
            lang_tok = torch.ones(1, 48, dtype=torch.long)
            lang_mask = torch.ones(1, 48, dtype=torch.bool)
            cam_list = [imgs_512[:1], imgs_512[1:2]]
            cam_masks = [torch.ones(1, dtype=torch.bool), torch.ones(1, dtype=torch.bool)]

            eng_cpu_vis = attach_tt_inference(smol, use_tt_vision=False)
            with torch.no_grad():
                _ = eng_cpu_vis.sample_actions(cam_list, cam_masks, lang_tok, lang_mask, state, noise=fixed_noise.clone())
                t0 = time.perf_counter()
                act_cpu_vis = eng_cpu_vis.sample_actions(cam_list, cam_masks, lang_tok, lang_mask, state, noise=fixed_noise.clone())
                e2e_cpu_vis_ms = (time.perf_counter() - t0) * 1000.0

            eng_tt_vis = attach_tt_inference(smol, use_tt_vision=True)
            with torch.no_grad():
                _ = eng_tt_vis.sample_actions(cam_list, cam_masks, lang_tok, lang_mask, state, noise=fixed_noise.clone())
                t0 = time.perf_counter()
                act_tt_vis = eng_tt_vis.sample_actions(cam_list, cam_masks, lang_tok, lang_mask, state, noise=fixed_noise.clone())
                e2e_tt_vis_ms = (time.perf_counter() - t0) * 1000.0
            e2e_act_pcc = float(torch.corrcoef(torch.stack([act_cpu_vis.flatten(), act_tt_vis.flatten()]))[0, 1])

            del smol, tt_smol_vis, eng_cpu_vis, eng_tt_vis

            # --- 3. pi0.5 SigLIP-SO400M (2x 224x224 + PaliGemma projector) ---
            pi = PI05Policy.from_pretrained("lerobot/pi05_base").to("cpu").eval()
            t0 = time.perf_counter()
            with torch.no_grad():
                ref_pi = pi.model.paligemma_with_expert.embed_image(imgs_224).float()
            cpu_pi_ms = (time.perf_counter() - t0) * 1000.0

            tt_pi_vis = SigLIPVisionTTNN.from_pi05_policy(pi)
            _ = tt_pi_vis(imgs_224)  # warmup
            t0 = time.perf_counter()
            for _ in range(5):
                out_pi = tt_pi_vis(imgs_224)
            tt_pi_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
            pi_vis_pcc = float(torch.corrcoef(torch.stack([ref_pi.flatten(), out_pi.flatten()]))[0, 1])
        finally:
            ttml.close_device_mesh()

        res = {
            "smol_vis_pcc": smol_vis_pcc,
            "smol_vis_cpu_ms": cpu_smol_ms,
            "smol_vis_tt_ms": tt_smol_ms,
            "smol_vis_speedup": cpu_smol_ms / tt_smol_ms,
            "smol_e2e_cpu_vis_ms": e2e_cpu_vis_ms,
            "smol_e2e_tt_vis_ms": e2e_tt_vis_ms,
            "smol_e2e_speedup": e2e_cpu_vis_ms / e2e_tt_vis_ms,
            "smol_e2e_act_pcc": e2e_act_pcc,
            "pi_vis_pcc": pi_vis_pcc,
            "pi_vis_cpu_ms": cpu_pi_ms,
            "pi_vis_tt_ms": tt_pi_ms,
            "pi_vis_speedup": cpu_pi_ms / tt_pi_ms,
        }
        print("RESULT_JSON:" + json.dumps(res), flush=True)
        """
    )
    res = _run_on_chip(0, code, timeout=300)
    print(f"\n[Blackhole ttnn SigLIP] {json.dumps(res, indent=2)}")
    assert res["smol_vis_pcc"] >= 0.999, f"SmolVLA SigLIP PCC < 0.999: {res['smol_vis_pcc']}"
    assert res["pi_vis_pcc"] >= 0.999, f"pi0.5 SigLIP-SO400M PCC < 0.999: {res['pi_vis_pcc']}"
    assert res["smol_vis_speedup"] >= 10.0
    assert res["pi_vis_speedup"] >= 15.0
    assert res["smol_e2e_speedup"] >= 2.5
    assert res["smol_e2e_act_pcc"] >= 0.9995


def test_pi05_megakernel_adapter_and_policy_runner() -> None:
    """Verify changh95/tt-pi-0.5 megakernel adapter contract & LeRobot PolicyRunner integration."""
    if not PI05_RTC_CKPT.is_dir():
        pytest.skip(f"Phase 3 pi0.5 RTC checkpoint not found at {PI05_RTC_CKPT}")

    from lerobot.inference import ExecutionMode, FeatureSpec, ObservationSnapshot
    from lerobot.policies import RTCConfig
    from lerobot.remote_inference import (
        ExecutionConfig,
        ModelConfig,
        ServerConfig,
    )
    from lerobot.transport import ZenohConfig
    from tt_lerobot.serve.policy_server import load_tt_deployment

    ckpt_cfg_json = json.loads((PI05_RTC_CKPT / "config.json").read_text())
    in_feats = ckpt_cfg_json["input_features"]
    state_dim = int(in_feats["observation.state"]["shape"][0])
    cam_keys = [k for k, v in in_feats.items() if v["type"] == "VISUAL"]

    calls: list[dict] = []

    class _MockTTPI05Megakernel:
        """Simulates an external changh95/tt-pi-0.5 53ms megakernel backend."""

        supports_rtc_trained = True

        def __init__(self, policy, checkpoint_path=None):
            self.policy = policy
            self.checkpoint_path = checkpoint_path

        def sample_actions(
            self,
            images,
            img_masks,
            tokens,
            masks,
            *,
            noise=None,
            num_steps=None,
            hard_prefix=None,
            hard_prefix_mask=None,
            inference_delay=None,
        ):
            calls.append(
                {
                    "n_cams": len(images),
                    "tokens_shape": tuple(tokens.shape),
                    "num_steps": num_steps,
                    "has_hard_prefix": hard_prefix is not None,
                    "hard_prefix_steps": (
                        int(hard_prefix_mask[0].any(dim=-1).sum().item()) if hard_prefix_mask is not None else 0
                    ),
                    "inference_delay": inference_delay,
                }
            )
            bsz = int(tokens.shape[0])
            seq_s = int(self.policy.config.chunk_size)
            out = np.zeros((bsz, seq_s, 6), dtype=np.float32)
            out[:, :, 0] = 0.25
            if hard_prefix is not None and hard_prefix_mask is not None:
                m = hard_prefix_mask[0, :, 0].cpu().numpy()
                out[0, m, :] = hard_prefix[0, m, :6].cpu().numpy()
            return out

    server_features = [
        FeatureSpec(
            name="observation.state",
            shape=(state_dim,),
            dtype="float32",
            names=tuple(f"state_{i}" for i in range(state_dim)),
            semantics="so101-state-v1",
        )
    ]
    for ck in cam_keys:
        _, h, w = in_feats[ck]["shape"]
        server_features.append(
            FeatureSpec(
                name=ck,
                shape=(int(h), int(w), 3),
                dtype="uint8",
                kind="rgb",
                semantics=f"rgb-{ck.split('.')[-1]}-v1",
            )
        )

    server_cfg = ServerConfig(
        deployment="pi05-megakernel-test",
        model=ModelConfig(repo_or_path=str(PI05_RTC_CKPT), device="cpu"),
        execution=ExecutionConfig(
            supported_modes=["chunk", "rtc_trained"],
            action_fps=30.0,
            rtc=RTCConfig(enabled=True, mode="trained", execution_horizon=12),
            action_deadline_s=15.0,
            warmup_calls=2,
        ),
        zenoh=ZenohConfig(mode="peer", listen_endpoints=["tcp/127.0.0.1:0"], connect_endpoints=[]),
        semantics="so101-degrees-v1",
        robot_type="so101_follower",
        features=server_features,
        action_feature=FeatureSpec(
            name="action",
            shape=(6,),
            dtype="float32",
            names=(
                "shoulder_pan.pos",
                "shoulder_lift.pos",
                "elbow_flex.pos",
                "wrist_flex.pos",
                "wrist_roll.pos",
                "gripper.pos",
            ),
            semantics="so101-degrees-v1",
        ),
    )

    runner, identity = load_tt_deployment(
        server_cfg,
        engine="megakernel",
        backend=_MockTTPI05Megakernel,
    )
    assert identity
    assert ExecutionMode.CHUNK in runner.capabilities.modes
    assert ExecutionMode.RTC_TRAINED in runner.capabilities.modes

    obs_dict = {"observation.state": np.zeros((state_dim,), dtype=np.float32)}
    for ck in cam_keys:
        _, h, w = in_feats[ck]["shape"]
        obs_dict[ck] = np.zeros((int(h), int(w), 3), dtype=np.uint8)
    obs = ObservationSnapshot(
        obs_dict,
        0.0,
        "Pick up the pink lego brick",
        observation_id="obs-1",
    )
    pred_chunk = runner.predict(obs, mode=ExecutionMode.CHUNK, inference_delay=0)
    assert pred_chunk.canonical_actions.shape == (runner.capabilities.execution_steps, 6)
    assert torch.isfinite(pred_chunk.canonical_actions).all()

    pred_rtc0 = runner.predict(obs, mode=ExecutionMode.RTC_TRAINED, inference_delay=0)
    pred_rtc = runner.predict(
        obs,
        mode=ExecutionMode.RTC_TRAINED,
        inference_delay=4,
        model_continuation=pred_rtc0.model_actions,
        canonical_continuation=pred_rtc0.canonical_actions,
    )
    assert pred_rtc.canonical_actions.shape == (runner.capabilities.execution_steps, 6)
    assert torch.isfinite(pred_rtc.canonical_actions).all()
    # Confirm the megakernel received hard_prefix with 4 conditioned steps on RTC_TRAINED!
    rtc_calls = [c for c in calls if c["has_hard_prefix"] and c["inference_delay"] == 4]
    assert len(rtc_calls) >= 1 and rtc_calls[-1]["hard_prefix_steps"] == 4
    print(f"\n[tt-pi-0.5 Megakernel Adapter] PolicyRunner chunk + RTC_TRAINED PASS! total_calls={len(calls)}")


@pytest.mark.tt
def test_blackhole_closed_loop_sim_eval_pusht(tmp_path: Path) -> None:
    """Run unmodified lerobot-eval (eval_policy_all) on Blackhole Chip 0 in PushT-v0."""
    if not SMOLVLA_PUSHT_CKPT.is_dir():
        pytest.skip(f"PushT SmolVLA checkpoint not found at {SMOLVLA_PUSHT_CKPT}")

    out_dir = tmp_path / "eval_pusht"
    code = textwrap.dedent(
        f"""
        import json
        from pathlib import Path
        from tt_lerobot.eval.eval_cli import evaluate_policy_on_blackhole

        info = evaluate_policy_on_blackhole(
            policy_path={str(SMOLVLA_PUSHT_CKPT)!r},
            env_type="pusht",
            n_episodes=2,
            batch_size=1,
            max_episode_steps=100,
            max_episodes_rendered=1,
            seed=42,
            output_dir={str(out_dir)!r},
            rename_map={{"observation.image": "observation.images.camera1"}},
            task_override="Push the T-shaped block onto the T-shaped target.",
            engine="ttml",
            use_tt_vision=True,
        )
        videos = sorted(str(p) for p in Path({str(out_dir)!r}).rglob("*.mp4"))
        video_sizes = [Path(v).stat().st_size for v in videos]
        res = {{
            "overall": info["overall"],
            "tt_wall_s": info["tt_wall_s"],
            "videos": videos,
            "video_sizes": video_sizes,
            "eval_info_exists": (Path({str(out_dir)!r}) / "eval_info.json").is_file(),
        }}
        print("RESULT_JSON:" + json.dumps(res), flush=True)
        """
    )
    res = _run_on_chip(0, code, timeout=180)
    print(f"\n[Blackhole PushT lerobot-eval] {json.dumps(res, indent=2)}")
    assert res["eval_info_exists"]
    assert res["overall"]["eval_ep_s"] > 0
    assert np.isfinite(res["overall"]["avg_sum_reward"])
    assert np.isfinite(res["overall"]["avg_max_reward"])
    assert len(res["videos"]) >= 1 and res["video_sizes"][0] > 5_000
