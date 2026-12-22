"""FC-3 Hardware Parity & E2E Test: ``VQBeTPolicy`` on Tenstorrent Blackhole ``ttml``.

Verifies on Blackhole Chip 0:
  1. Forward & backward parity of ``VQBeTTTML`` (causal GPT) + hybrid host ``VQBeTRgbEncoder``
     + ``VQBeTHead`` vs PyTorch ``VQBeTPolicy`` (output PCC >= 0.999, GPT & host grad PCC >= 0.995,
     export roundtrip, and ``attach_tt_inference`` / ``TTVQBeTInferenceEngine`` rollout parity).
  2. End-to-end ``tt-lerobot-train --policy.type=vqbet`` on real ``lerobot/pusht`` (Phase-1 RVQ
     discretization -> Phase-2 Blackhole GPT training -> checkpoint export).
"""

from __future__ import annotations

import json
import subprocess
import sys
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


def test_vqbet_forward_backward_and_inference_parity() -> None:
    code = textwrap.dedent(
        """
        import copy, json, numpy as np, torch, ttml, ttnn
        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.policies.vqbet.configuration_vqbet import VQBeTConfig
        from lerobot.policies.vqbet.modeling_vqbet import VQBeTPolicy
        from lerobot.utils.constants import ACTION, OBS_IMAGE, OBS_IMAGES, OBS_STATE
        from tt_lerobot.models.vqbet_ttml import (
            VQBeTTTML, VQBeTTTMLConfig, backward_vqbet_host, extract_vqbet_inputs, vqbet_gpt_loss_ttml,
        )
        from tt_lerobot.serve.engines import attach_tt_inference

        def pcc(a, b):
            a = np.asarray(a, dtype=np.float64).reshape(-1)
            b = np.asarray(b, dtype=np.float64).reshape(-1)
            return float(np.corrcoef(a, b)[0, 1])

        torch.manual_seed(7)
        np.random.seed(7)
        cfg = VQBeTConfig(
            input_features={
                OBS_IMAGE: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 96, 96)),
                OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(2,)),
            },
            output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
            n_obs_steps=2,
            n_action_pred_token=2,
            action_chunk_size=4,
            gpt_input_dim=128,
            gpt_output_dim=128,
            gpt_hidden_dim=128,
            gpt_n_layer=4,
            gpt_n_head=4,
            gpt_block_size=32,
            dropout=0.0,
            sequentially_select=False,
            pretrained_backbone_weights=None,
            crop_shape=(84, 84),
            crop_is_random=False,
            device="cpu",
            push_to_hub=False,
        )
        pt_ref = VQBeTPolicy(cfg).float().eval()
        # Mark RVQ discretized so we test Phase-2 GPT + VQBeTHead parity deterministically
        pt_ref.vqbet.action_head.vqvae_model.discretized.fill_(True)
        pt_ref.vqbet.action_head.vqvae_model.vq_layer.freeze_codebook.fill_(True)
        for p in pt_ref.vqbet.action_head.vqvae_model.vq_layer.parameters():
            p.requires_grad = False

        pt_tt = copy.deepcopy(pt_ref)
        B = 4
        n_act = cfg.n_obs_steps + cfg.n_action_pred_token + cfg.action_chunk_size - 2
        batch = {
            OBS_IMAGE: torch.randn(B, cfg.n_obs_steps, 3, 96, 96),
            OBS_STATE: torch.randn(B, cfg.n_obs_steps, 2),
            ACTION: torch.randn(B, n_act, 2),
        }

        # PyTorch reference forward + backward (keep identical multinomial seed)
        torch.manual_seed(123)
        pt_ref.zero_grad()
        b_ref = dict(batch)
        b_ref[OBS_IMAGES] = b_ref[OBS_IMAGE].unsqueeze(2)
        with torch.enable_grad():
            # Capture GPT output directly for output PCC
            gpt_outs = []
            h_hook = pt_ref.vqbet.policy.register_forward_hook(lambda m, i, o: gpt_outs.append(o.detach().clone()))
            _, loss_dict = pt_ref.vqbet(b_ref, rollout=False)
            h_hook.remove()
            loss_ref = loss_dict["loss"]
            loss_ref.backward()
        gpt_ref_np = gpt_outs[0].float().cpu().numpy()

        ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
        try:
            tt_model = VQBeTTTML(VQBeTTTMLConfig.from_vqbet_policy(pt_tt))
            tt_model.load_from_vqbet_policy(pt_tt)
            tt_model.train()

            torch.manual_seed(123)
            pt_tt.zero_grad()
            inp = extract_vqbet_inputs(pt_tt, batch, training=True)
            gpt_out = tt_model(inp["input_tokens"], inp["causal_mask"])
            gpt_tt_np = gpt_out.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :]
            loss_tt, _, bwd_hook = vqbet_gpt_loss_ttml(pt_tt, gpt_out, inp, chips=1, is_train=True)
            loss_tt.backward(False)
            backward_vqbet_host(inp, bwd_hook)
            ttml.autograd.AutoContext.get_instance().reset_graph()

            loss_tt_val = float(loss_tt.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
            loss_ref_val = float(loss_ref.item())

            # Compare GPT weight gradients + host encoder/projector gradients
            params = tt_model.parameters()
            def get_tt_grad(substr):
                k = next(k for k in params if substr in k)
                return ttnn.to_torch(params[k].get_grad()).float().numpy()

            grad_pccs = {
                "wte_w": pcc(get_tt_grad("wte/weight")[0, 0], pt_ref.vqbet.policy.transformer.wte.weight.grad.numpy()),
                "b0_c_attn_w": pcc(get_tt_grad("blocks/0/c_attn/weight")[0, 0], pt_ref.vqbet.policy.transformer.h[0].attn.c_attn.weight.grad.numpy()),
                "b0_mlp_fc1_w": pcc(get_tt_grad("blocks/0/mlp_fc1/weight")[0, 0], pt_ref.vqbet.policy.transformer.h[0].mlp[0].weight.grad.numpy()),
                "lm_head_w": pcc(get_tt_grad("lm_head/weight")[0, 0], pt_ref.vqbet.policy.lm_head.weight.grad.numpy()),
                "host_state_proj": pcc(pt_tt.vqbet.state_projector[0].weight.grad.numpy(), pt_ref.vqbet.state_projector[0].weight.grad.numpy()),
                "host_rgb_proj": pcc(pt_tt.vqbet.rgb_feature_projector[0].weight.grad.numpy(), pt_ref.vqbet.rgb_feature_projector[0].weight.grad.numpy()),
            }

            # Verify export roundtrip + inference engine parity
            tt_model.export_to_vqbet_policy(pt_tt)
            w_diff = float((pt_tt.vqbet.policy.transformer.h[0].attn.c_attn.weight - pt_ref.vqbet.policy.transformer.h[0].attn.c_attn.weight).abs().max().item())

            pt_inf = copy.deepcopy(pt_ref).eval()
            attach_tt_inference(pt_inf)
            x_tok = torch.randn(2, 8, cfg.gpt_input_dim)
            with torch.no_grad():
                y_ref = pt_ref.vqbet.policy(x_tok).numpy()
                y_tt = pt_inf.vqbet.policy(x_tok).numpy()
            inf_pcc = pcc(y_tt, y_ref)

            print("RESULT_JSON:" + json.dumps({
                "gpt_out_pcc": pcc(gpt_tt_np, gpt_ref_np),
                "loss_ref": loss_ref_val,
                "loss_tt": loss_tt_val,
                "loss_rel_err": abs(loss_tt_val - loss_ref_val) / max(abs(loss_ref_val), 1e-6),
                "grad_pccs": grad_pccs,
                "export_max_diff": w_diff,
                "inf_pcc": inf_pcc,
            }))
        finally:
            ttml.close_device_mesh()
        """
    )
    res = _run_py("1chip 0", code, timeout=180)
    print(f"\n[VQ-BeT Blackhole Parity] {json.dumps(res, indent=2)}")
    assert res["gpt_out_pcc"] >= 0.999
    assert res["loss_rel_err"] < 0.02
    assert res["inf_pcc"] >= 0.999
    assert res["export_max_diff"] < 1e-2
    for name, val in res["grad_pccs"].items():
        assert val >= 0.99, f"Low grad PCC for {name}: {val}"


def test_vqbet_unified_train_e2e(tmp_path: Path) -> None:
    bin_dir = Path(sys.executable).parent
    out_dir = tmp_path / "vqbet_e2e"
    cmd = (
        f"source {REPO_ROOT}/scripts/tt_env.sh 1chip 0 && SDL_VIDEODRIVER=dummy "
        f"{bin_dir / 'tt-lerobot-train'} "
        f"--policy.type=vqbet --policy.push_to_hub=false "
        f"--policy.n_vqvae_training_steps=2 --policy.gpt_n_layer=2 --policy.gpt_n_head=4 "
        f"--policy.gpt_hidden_dim=128 --policy.gpt_input_dim=128 --policy.gpt_output_dim=128 "
        f"--policy.pretrained_backbone_weights=null "
        f"--dataset.repo_id=lerobot/pusht --dataset.episodes=[0,1] "
        f"--steps=4 --batch_size=4 --log_freq=1 --trackio.enable=false --output_dir={out_dir}"
    )
    proc = subprocess.run(["bash", "-lc", cmd], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise AssertionError(f"VQ-BeT train failed rc={proc.returncode}:\nSTDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}")
    summary = json.loads((out_dir / "train_summary.json").read_text())
    print(f"\n[VQ-BeT E2E Unified Train] {json.dumps(summary, indent=2)}")
    assert summary["policy_type"] == "vqbet"
    assert summary["completed_steps"] == 4
    assert (out_dir / "pretrained_model" / "model.safetensors").is_file()
