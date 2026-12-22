"""Track 2A Hardware Verification: 4-Chip ``ttml.fsdp`` + ``RunnerType.MemoryEfficient``.

Verifies on Tenstorrent QuietBox 2 (Blackhole p300c):
  1. ``test_pi05_memory_efficient_gradient_parity`` (1-chip):
     Compares ``runner_type="default"`` vs ``runner_type="memory_efficient"``
     (``ttml.models.memory_efficient_runner`` gradient checkpointing) on a scaled
     π0.5 model with unfrozen VLM + Expert, asserting forward & gradient PCC >= 0.9999.
  2. ``test_pi05_4chip_fsdp_full_vlm_unfreeze`` (4-chip QuietBox 2):
     Unfreezes **ALL 18 layers of PaliGemma-2B + ALL 18 layers of Gemma-300M AdaRMS**
     (~2.33B trainable parameters — which OOMs 16 GB/chip under replicated DDP!) using
     4-chip ``ttml.fsdp.fully_shard`` + ``memory_efficient_runner`` + ``ttml.optimizers.AdamW``,
     verifying:
       - Parameter shapes are 4x sharded across the ``fsdp`` mesh axis
       - Forward + backward + ``ttml.sync_gradients`` + AdamW steps run cleanly within 16 GB DRAM
       - Loss decreases over 4 steps with finite weights and clean unshard→export roundtrip.

Run on QuietBox 2:
  pytest tests/test_fsdp_and_mem_eff.py -v -s
"""

from __future__ import annotations

import json
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.tt

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_tt_subproc(mode: str, code: str, timeout: int = 300) -> dict:
    cmd = (
        f"source {REPO_ROOT}/scripts/tt_env.sh {mode} && "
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
            f"Subprocess ({mode}) failed rc={proc.returncode}:\n"
            f"STDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}"
        )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:") :])
    raise AssertionError(f"No RESULT_JSON in stdout:\n{proc.stdout[-2000:]}")


def test_pi05_memory_efficient_gradient_parity() -> None:
    """Verify memory_efficient_runner matches default runner forward & backward gradients."""
    code = textwrap.dedent(
        """
        import json, numpy as np, ttml, ttnn
        from tt_lerobot.models.pi05_ttml import PI05FlowMatchingTTML, PI05TTMLConfig
        from tt_lerobot.ops.attention import make_attention_mask_tensor
        from tt_lerobot.ops.losses import masked_mse_loss
        from tt_lerobot.ops.rope import build_hf_rope_cos_sin

        ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
        try:
            def run_once(runner_type: str):
                rng = np.random.default_rng(7)
                cfg = PI05TTMLConfig(
                    vlm_width=256, vlm_mlp_dim=512,
                    expert_width=128, expert_mlp_dim=256,
                    depth=2, num_heads=4, num_kv_heads=1, head_dim=64,
                    max_action_dim=32, chunk_size=16,
                    train_expert_only=False, include_vlm_layers=True,
                    runner_type=runner_type,
                )
                model = PI05FlowMatchingTTML(cfg)
                # Deterministic identical weights across both runs
                for name, p in sorted(model.parameters().items()):
                    arr = rng.normal(0.0, 0.02, size=tuple(p.shape())).astype(np.float32)
                    p.set_value(ttml.autograd.Tensor.from_numpy(arr, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16).get_value())
                model.train()

                B, S_p, S_s = 2, 32, 16
                prefix = ttml.autograd.Tensor.from_numpy(
                    rng.normal(0, 0.2, (B, 1, S_p, 256)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
                )
                noisy = ttml.autograd.Tensor.from_numpy(
                    rng.normal(0, 0.2, (B, 1, S_s, 32)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
                )
                tsin = ttml.autograd.Tensor.from_numpy(
                    rng.normal(0, 0.2, (B, 1, 1, 128)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
                )
                target = ttml.autograd.Tensor.from_numpy(
                    rng.normal(0, 0.2, (B, 1, S_s, 32)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
                )
                lmask = ttml.autograd.Tensor.from_numpy(
                    np.ones((B, 1, S_s, 32), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
                )
                att_p = np.ones((B, S_p, S_p), dtype=bool)
                att_a = np.ones((B, S_s, S_p + S_s), dtype=bool)
                pos_p = np.broadcast_to(np.arange(S_p)[None, :], (B, S_p)).copy()
                pos_e = np.broadcast_to((S_p + np.arange(S_s))[None, :], (B, S_s)).copy()
                cp, sp = build_hf_rope_cos_sin(pos_p, 64, 10_000.0)
                ce, se = build_hf_rope_cos_sin(pos_e, 64, 10_000.0)

                out = model(
                    noisy_actions=noisy, time_emb_sin=tsin,
                    mask_action=make_attention_mask_tensor(att_a),
                    cos_exp=ce, sin_exp=se,
                    prefix_embs=prefix, mask_prefix=make_attention_mask_tensor(att_p),
                    cos_prefix=cp, sin_prefix=sp,
                )
                loss = masked_mse_loss(out, target, lmask, valid_count=float(B * S_s * 32))
                loss.backward(False)
                grads = {
                    k: ttnn.to_torch(p.get_grad()).float().numpy()
                    for k, p in model.trainable_parameters().items()
                    if p.is_grad_initialized()
                }
                out_np = out.to_numpy(ttnn.DataType.FLOAT32)
                loss_val = float(loss.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
                ttml.autograd.AutoContext.get_instance().reset_graph()
                return out_np, loss_val, grads

            o_def, l_def, g_def = run_once("default")
            o_mem, l_mem, g_mem = run_once("memory_efficient")

            out_pcc = float(np.corrcoef(o_def.ravel(), o_mem.ravel())[0, 1])
            grad_pccs = {}
            for k in sorted(g_def):
                if k in g_mem and np.std(g_def[k]) > 1e-8:
                    grad_pccs[k] = float(np.corrcoef(g_def[k].ravel(), g_mem[k].ravel())[0, 1])
            min_pcc = min(grad_pccs.values())
            print("RESULT_JSON:" + json.dumps({
                "out_pcc": out_pcc,
                "loss_diff": abs(l_def - l_mem),
                "n_grads": len(grad_pccs),
                "min_grad_pcc": min_pcc,
            }))
        finally:
            ttml.close_device_mesh()
        """
    )
    res = _run_tt_subproc("1chip 0", code, timeout=120)
    print(f"\n[mem-eff parity] {res}")
    assert res["out_pcc"] >= 0.99999
    assert res["loss_diff"] <= 1e-4
    assert res["min_grad_pcc"] >= 0.9999


@pytest.mark.multichip
def test_pi05_4chip_fsdp_full_vlm_unfreeze() -> None:
    """Full 2.33B PaliGemma-2B + Gemma-300M AdaRMS unfrozen training on 4 Blackhole chips via FSDP."""
    code = textwrap.dedent(
        """
        import json, time, numpy as np, ttml, ttnn
        from tt_lerobot.models.pi05_ttml import PI05FlowMatchingTTML, PI05TTMLConfig
        from tt_lerobot.ops.attention import make_attention_mask_tensor
        from tt_lerobot.ops.losses import masked_mse_loss
        from tt_lerobot.ops.rope import build_hf_rope_cos_sin

        ttml.open_device_mesh(ttml.Mesh((1, 4), ("tp", "fsdp")))
        try:
            mesh = ttml.mesh()
            dev = ttml.autograd.AutoContext.get_instance().get_device()
            fsdp_mapper = mesh.axis_mapper("fsdp", tdim=0)
            loss_composer = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0)

            # Full production π0.5 geometry: 18L PaliGemma-2B + 18L Gemma-300M AdaRMS, ALL UNFROZEN!
            cfg = PI05TTMLConfig(
                vlm_width=2048, vlm_mlp_dim=16384,
                expert_width=1024, expert_mlp_dim=4096,
                depth=18, num_heads=8, num_kv_heads=1, head_dim=256,
                max_action_dim=32, chunk_size=50,
                train_expert_only=False, include_vlm_layers=True,
                runner_type="memory_efficient",
            )
            t0 = time.perf_counter()
            model = PI05FlowMatchingTTML(cfg)
            n_params_full = sum(int(np.prod(p.shape())) for p in model.trainable_parameters().values())
            n_wrapped = model.apply_fsdp(mesh_axis="fsdp", reshard_after_forward=True)
            n_params_sharded = sum(int(np.prod(p.shape())) for p in model.trainable_parameters().values())
            setup_s = time.perf_counter() - t0

            trainable = model.trainable_parameters()
            opt_cfg = ttml.optimizers.AdamWConfig.make(
                lr=1e-4, beta1=0.9, beta2=0.999, epsilon=1e-8,
                weight_decay=0.0, stochastic_rounding=True,
            )
            opt = ttml.optimizers.AdamW(trainable, opt_cfg)

            rng = np.random.default_rng(42)
            B, S_p, S_s = 4, 256, 50  # 1 sample/chip across 4 chips
            prefix_np = rng.normal(0, 0.1, (B, 1, S_p, 2048)).astype(np.float32)
            noisy_np = rng.normal(0, 0.2, (B, 1, S_s, 32)).astype(np.float32)
            tsin_np = rng.normal(0, 0.2, (B, 1, 1, 1024)).astype(np.float32)
            target_np = rng.normal(0, 0.2, (B, 1, S_s, 32)).astype(np.float32)
            lmask_np = np.ones((B, 1, S_s, 32), dtype=np.float32)
            att_p = np.ones((B, S_p, S_p), dtype=bool)
            att_a = np.ones((B, S_s, S_p + S_s), dtype=bool)
            pos_p = np.broadcast_to(np.arange(S_p)[None, :], (B, S_p)).copy()
            pos_e = np.broadcast_to((S_p + np.arange(S_s))[None, :], (B, S_s)).copy()
            cp, sp = build_hf_rope_cos_sin(pos_p, 256, 10_000.0, mapper=fsdp_mapper)
            ce, se = build_hf_rope_cos_sin(pos_e, 256, 10_000.0, mapper=fsdp_mapper)
            mp = make_attention_mask_tensor(att_p, mapper=fsdp_mapper)
            ma = make_attention_mask_tensor(att_a, mapper=fsdp_mapper)

            prefix = ttml.autograd.Tensor.from_numpy(prefix_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, fsdp_mapper)
            noisy = ttml.autograd.Tensor.from_numpy(noisy_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, fsdp_mapper)
            tsin = ttml.autograd.Tensor.from_numpy(tsin_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, fsdp_mapper)
            target = ttml.autograd.Tensor.from_numpy(target_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, fsdp_mapper)
            lmask = ttml.autograd.Tensor.from_numpy(lmask_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, fsdp_mapper)

            losses, step_ms = [], []
            for step in range(4):
                ts = time.perf_counter()
                opt.zero_grad()
                out = model(
                    noisy_actions=noisy, time_emb_sin=tsin,
                    mask_action=ma, cos_exp=ce, sin_exp=se,
                    prefix_embs=prefix, mask_prefix=mp, cos_prefix=cp, sin_prefix=sp,
                )
                loss = masked_mse_loss(out, target, lmask, valid_count=float((B // 4) * S_s * 32))
                loss.backward(False)
                ttml.autograd.AutoContext.get_instance().reset_graph()
                ttml.sync_gradients(trainable)
                opt.step()
                dt = (time.perf_counter() - ts) * 1000.0
                lv = float(np.mean(loss.to_numpy(ttnn.DataType.FLOAT32, composer=loss_composer).reshape(-1)))
                losses.append(lv)
                step_ms.append(dt)

            # Verify clean unshard -> reshard roundtrip for checkpoint export
            model.unshard_fsdp()
            n_params_unsharded = sum(int(np.prod(p.shape())) for p in model.trainable_parameters().values())
            model.reshard_fsdp()

            print("RESULT_JSON:" + json.dumps({
                "n_params_full": n_params_full,
                "n_params_sharded_per_chip": n_params_sharded,
                "n_params_unsharded": n_params_unsharded,
                "shard_ratio": n_params_full / max(n_params_sharded, 1),
                "n_wrapped": n_wrapped,
                "setup_s": setup_s,
                "losses": losses,
                "steady_step_ms": float(np.median(step_ms[1:])),
            }))
        finally:
            ttml.close_device_mesh()
        """
    )
    res = _run_tt_subproc("4chip", code, timeout=240)
    print(f"\n[4-chip FSDP 2.33B full VLM unfreeze] {res}")
    assert res["n_params_full"] > 2_200_000_000
    assert res["shard_ratio"] > 3.9, f"Expected ~4x FSDP sharding, got {res['shard_ratio']:.2f}x"
    assert res["n_params_unsharded"] == res["n_params_full"]
    assert all(np.isfinite(x) for x in res["losses"])
    assert res["losses"][-1] < res["losses"][0], f"Expected loss drop: {res['losses']}"
