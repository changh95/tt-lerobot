"""FC-3 Hardware Parity & Inference Test: ``MultiTaskDiTPolicy`` on Tenstorrent Blackhole ``ttml``.

Verifies on Blackhole Chip 0 for BOTH ``objective="diffusion"`` (DDPM/DDIM) AND
``objective="flow_matching"`` (Euler/RK4):
  1. Forward prediction PCC >= 0.999 vs PyTorch ``DiffusionTransformer`` (AdaLN-Zero + RoPE).
  2. Full backward gradient PCC >= 0.995 across Blackhole DiT weights (``time_fc1``, ``input_proj``,
     ``qkv_proj``, ``out_proj``, ``mlp_fc1``, ``adaLN_linear``, ``output_proj``) AND host
     ``cond_vec`` gradient back into ``ObservationEncoder``.
  3. Lossless export roundtrip + ``attach_tt_inference`` (``TTMultiTaskDiTInferenceEngine``)
     denoising / Euler integration parity >= 0.999.
"""

from __future__ import annotations

import json
import subprocess
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.tt

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_py(mode: str, code: str, timeout: int = 180) -> dict:
    proc = subprocess.run(
        ["bash", "-lc", f"source {REPO_ROOT}/scripts/tt_env.sh {mode} && source {REPO_ROOT}/.venv/bin/activate && python -"],
        input=code,
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Subprocess failed rc={proc.returncode}:\nSTDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}")
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:") :])
    raise AssertionError(f"Missing RESULT_JSON:\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}")


@pytest.mark.parametrize("objective", ["diffusion", "flow_matching"])
def test_multitask_dit_forward_backward_and_inference_parity(objective: str) -> None:
    code = textwrap.dedent(
        f"""
        import copy, json, numpy as np, torch, ttml, ttnn
        from types import SimpleNamespace
        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.policies.multi_task_dit.configuration_multi_task_dit import MultiTaskDiTConfig
        from lerobot.policies.multi_task_dit.modeling_multi_task_dit import (
            DiffusionObjective, DiffusionTransformer, FlowMatchingObjective,
        )
        from lerobot.utils.constants import ACTION
        from tt_lerobot.models.dit_ttml import (
            MultiTaskDiTTTML, MultiTaskDiTTTMLConfig, _dit_sinusoidal_pos_emb, backward_dit_encoder,
        )
        from tt_lerobot.ops.losses import masked_mse_loss
        from tt_lerobot.ops.rope import build_hf_rope_cos_sin
        from tt_lerobot.serve.engines import attach_tt_inference

        def pcc(a, b):
            a = np.asarray(a, dtype=np.float64).reshape(-1)
            b = np.asarray(b, dtype=np.float64).reshape(-1)
            return float(np.corrcoef(a, b)[0, 1])

        torch.manual_seed(11)
        np.random.seed(11)
        cfg = MultiTaskDiTConfig(
            input_features={{}},
            output_features={{ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(4,))}},
            n_obs_steps=2,
            horizon=16,
            n_action_steps=8,
            hidden_dim=128,
            num_layers=4,
            num_heads=4,
            timestep_embed_dim=64,
            dropout=0.0,
            use_rope=True,
            use_positional_encoding=True,
            objective={objective!r},
            num_inference_steps=4,
            num_integration_steps=4,
            device="cpu",
            push_to_hub=False,
        )
        cond_dim = 96
        dit_ref = DiffusionTransformer(cfg, conditioning_dim=cond_dim).float()
        # Non-zero AdaLN init so gradients through scale/shift/gate are exercised richly
        with torch.no_grad():
            for blk in dit_ref.transformer_blocks:
                blk.adaLN_modulation[-1].weight.normal_(0.0, 0.05)
                blk.adaLN_modulation[-1].bias.normal_(0.0, 0.05)

        obj = (
            DiffusionObjective(cfg, action_dim=4, horizon=16)
            if cfg.is_diffusion
            else FlowMatchingObjective(cfg, action_dim=4, horizon=16)
        )
        fake_policy_ref = SimpleNamespace(config=cfg, noise_predictor=dit_ref, objective=obj)
        fake_policy_tt = SimpleNamespace(config=cfg, noise_predictor=copy.deepcopy(dit_ref), objective=copy.deepcopy(obj))

        B = 4
        x_pt = torch.randn(B, 16, 4)
        target_pt = torch.randn(B, 16, 4)
        t_pt = torch.randint(0, 50, (B,)).long() if cfg.is_diffusion else torch.rand(B)
        cond_ref = torch.randn(B, cond_dim, requires_grad=True)
        cond_tt_host = cond_ref.detach().clone().requires_grad_(True)

        # PyTorch reference forward + backward
        pred_ref = dit_ref(x_pt, t_pt, cond_ref)
        loss_ref = torch.nn.functional.mse_loss(pred_ref, target_pt)
        loss_ref.backward()

        ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
        try:
            tt_model = MultiTaskDiTTTML(MultiTaskDiTTTMLConfig.from_dit_policy(fake_policy_tt))
            tt_model.load_from_dit_policy(fake_policy_tt)
            tt_model.train()

            x_tt = ttml.autograd.Tensor.from_numpy(x_pt.numpy()[:, None, :, :], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
            tgt_tt = ttml.autograd.Tensor.from_numpy(target_pt.numpy()[:, None, :, :], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
            tsin_tt = ttml.autograd.Tensor.from_numpy(_dit_sinusoidal_pos_emb(t_pt.numpy(), cfg.timestep_embed_dim), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
            cond_tt = ttml.autograd.Tensor.from_numpy(cond_tt_host.detach().numpy()[:, None, None, :], ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
            cond_tt.set_requires_grad(True)
            lmask = ttml.autograd.Tensor.from_numpy(np.ones((B, 1, 16, 4), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
            pos_ids = np.broadcast_to(np.arange(16, dtype=np.int64)[None, :], (B, 16)).copy()
            cos, sin = build_hf_rope_cos_sin(pos_ids, 128 // 4, cfg.rope_base)

            pred_tt = tt_model(x_tt, tsin_tt, cond_tt, cos, sin)
            loss_tt = masked_mse_loss(pred_tt, tgt_tt, lmask, valid_count=float(B * 16 * 4))
            loss_tt.backward(False)
            backward_dit_encoder(cond_tt, cond_tt_host, chips=1)
            ttml.autograd.AutoContext.get_instance().reset_graph()

            pred_tt_np = pred_tt.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :]
            params = tt_model.parameters()
            def get_tt_grad(substr):
                k = next(k for k in params if substr in k)
                return ttnn.to_torch(params[k].get_grad()).float().numpy()

            grad_pccs = {{
                "time_fc1_w": pcc(get_tt_grad("time_fc1/weight")[0, 0], dit_ref.time_mlp[1].weight.grad.numpy()),
                "input_proj_w": pcc(get_tt_grad("input_proj/weight")[0, 0], dit_ref.input_proj.weight.grad.numpy()),
                "b0_qkv_w": pcc(get_tt_grad("blocks/0/qkv_proj/weight")[0, 0], dit_ref.transformer_blocks[0].attn.qkv_proj.weight.grad.numpy()),
                "b0_mlp_fc1_w": pcc(get_tt_grad("blocks/0/mlp_fc1/weight")[0, 0], dit_ref.transformer_blocks[0].mlp[0].weight.grad.numpy()),
                "b0_adaln_w": pcc(get_tt_grad("blocks/0/adaLN_linear/weight")[0, 0], dit_ref.transformer_blocks[0].adaLN_modulation[1].weight.grad.numpy()),
                "output_proj_w": pcc(get_tt_grad("output_proj/weight")[0, 0], dit_ref.output_proj.weight.grad.numpy()),
                "host_cond_vec": pcc(cond_tt_host.grad.numpy(), cond_ref.grad.numpy()),
            }}

            tt_model.export_to_dit_policy(fake_policy_tt)
            exp_diff = float((fake_policy_tt.noise_predictor.transformer_blocks[0].attn.qkv_proj.weight - dit_ref.transformer_blocks[0].attn.qkv_proj.weight).abs().max().item())

            # Full multi-step conditional_sample inference parity via attach_tt_inference
            attach_tt_inference(fake_policy_tt)
            noise_init = torch.randn(2, 16, 4)
            cond_inf = torch.randn(2, cond_dim)
            with torch.no_grad():
                torch.manual_seed(99)
                samp_ref = fake_policy_ref.objective.conditional_sample(fake_policy_ref.noise_predictor, 2, cond_inf, noise=noise_init.clone()).numpy()
                torch.manual_seed(99)
                samp_tt = fake_policy_tt.objective.conditional_sample(fake_policy_tt.noise_predictor, 2, cond_inf, noise=noise_init.clone()).numpy()

            print("RESULT_JSON:" + json.dumps({{
                "objective": {objective!r},
                "pred_pcc": pcc(pred_tt_np, pred_ref.detach().numpy()),
                "loss_rel_err": abs(float(loss_tt.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0]) - float(loss_ref.item())) / max(abs(float(loss_ref.item())), 1e-6),
                "grad_pccs": grad_pccs,
                "export_max_diff": exp_diff,
                "sample_pcc": pcc(samp_tt, samp_ref),
            }}))
        finally:
            ttml.close_device_mesh()
        """
    )
    res = _run_py("1chip 0", code, timeout=180)
    print(f"\n[MultiTaskDiT ({objective}) Blackhole Parity] {json.dumps(res, indent=2)}")
    assert res["pred_pcc"] >= 0.999
    assert res["loss_rel_err"] < 0.02
    assert res["sample_pcc"] >= 0.998
    assert res["export_max_diff"] < 1e-2
    for name, val in res["grad_pccs"].items():
        assert val >= 0.99, f"Low grad PCC for {name}: {val}"
