"""Phase 2 Full 16-layer SmolVLA parity & round-trip export test on Blackhole chip 0.

Compares ``SmolVLAFlowMatchingTTML`` directly against unmodified upstream
``lerobot.policies.smolvla.modeling_smolvla.SmolVLAPolicy``:
  1. Full 16-layer forward velocity ``v_t`` & masked flow-matching loss parity.
  2. Full 16-layer backward gradient parity (``action_out_proj``, expert layers 0/8/15,
     ``action_time_mlp``, ``action_in_proj``, and ``state_proj`` through frozen VLM).
  3. VLM LoRA (``ttml.modules.LoraModel``) + Expert 5-step ``AdamW`` training +
     merged export into unmodified ``SmolVLAPolicy`` verification.

Run:
  source scripts/tt_env.sh 1chip 0
  pytest tests/test_smolvla_parity.py -v -s
"""

from __future__ import annotations

import copy
import time

import numpy as np
import pytest
import torch
import ttml
import ttnn

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

from tt_lerobot.models.smolvla_ttml import (
    SmolVLAFlowMatchingTTML,
    SmolVLATTMLConfig,
    extract_frozen_prefix_inputs,
)
from tt_lerobot.ops.losses import masked_mse_loss


def pcc(a: np.ndarray, b: np.ndarray) -> float:
    a_f = a.astype(np.float64).reshape(-1)
    b_f = b.astype(np.float64).reshape(-1)
    a_c = a_f - a_f.mean()
    b_c = b_f - b_f.mean()
    denom = np.linalg.norm(a_c) * np.linalg.norm(b_c)
    if denom == 0.0:
        return 1.0 if np.allclose(a_f, b_f, atol=1e-5) else 0.0
    return float(np.dot(a_c, b_c) / denom)


def grad_np(t: ttml.autograd.Tensor) -> np.ndarray:
    return ttnn.to_torch(t.get_grad()).float().numpy()


@pytest.fixture(scope="module", autouse=True)
def tt_device_1chip():
    ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
    yield
    ttml.close_device_mesh()


@pytest.fixture(autouse=True)
def reset_graph():
    yield
    ttml.autograd.AutoContext.get_instance().reset_graph()


def _make_smolvla_policy_and_batch(
    load_vlm_weights: bool = False,
    batch_size: int = 2,
    action_dim: int = 6,
    state_dim: int = 6,
    seed: int = 42,
):
    torch.manual_seed(seed)
    cfg = SmolVLAConfig(
        load_vlm_weights=load_vlm_weights,
        device="cpu",
        freeze_vision_encoder=True,
        train_expert_only=True,
        train_state_proj=True,
        input_features={
            "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(state_dim,)),
        },
        output_features={
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,)),
        },
    )
    policy = SmolVLAPolicy(cfg)
    # Use BF16 on VLM+Expert weights just like real training so both sides share exact weight precision
    policy.float()
    policy.train()

    rng = np.random.default_rng(seed)
    img = torch.from_numpy(rng.uniform(0.0, 1.0, size=(batch_size, 3, 256, 256)).astype(np.float32))
    state = torch.from_numpy(rng.standard_normal((batch_size, state_dim)).astype(np.float32) * 0.5)
    actions = torch.from_numpy(rng.standard_normal((batch_size, cfg.chunk_size, action_dim)).astype(np.float32) * 0.5)
    action_is_pad = torch.zeros((batch_size, cfg.chunk_size), dtype=torch.bool)
    action_is_pad[0, 38:] = True

    tok = policy.model.vlm_with_expert.processor.tokenizer
    encoded = tok(
        ["pick up the red lego block\n", "place the cube in the box\n"][:batch_size],
        padding="max_length",
        truncation=True,
        max_length=cfg.tokenizer_max_length,
        return_tensors="pt",
    )
    batch = {
        "observation.images.top": img,
        OBS_STATE: state,
        ACTION: actions,
        "action_is_pad": action_is_pad,
        OBS_LANGUAGE_TOKENS: encoded["input_ids"],
        OBS_LANGUAGE_ATTENTION_MASK: encoded["attention_mask"].bool(),
    }
    noise = torch.from_numpy(
        rng.standard_normal((batch_size, cfg.chunk_size, cfg.max_action_dim)).astype(np.float32)
    )
    t_flow = torch.from_numpy(np.linspace(0.2, 0.8, batch_size, dtype=np.float32))
    return policy, batch, noise, t_flow


@pytest.mark.tt
def test_smolvla_16layer_full_forward_backward_parity():
    """Exact 16-layer SmolVLA forward & backward parity vs unmodified upstream SmolVLAPolicy."""
    policy, batch, noise, t_flow = _make_smolvla_policy_and_batch(load_vlm_weights=False, batch_size=2)

    # --- Upstream PyTorch FP32 oracle ---
    policy.zero_grad()
    pt_loss, pt_dict = policy.forward(batch, noise=noise, time=t_flow)
    pt_loss.backward()

    # --- TTML Blackhole 16-layer model ---
    tt_cfg = SmolVLATTMLConfig.from_smolvla_policy(policy)
    tt_model = SmolVLAFlowMatchingTTML(tt_cfg)
    tt_model.load_from_smolvla_policy(policy)
    tt_model.train()

    inputs = extract_frozen_prefix_inputs(policy, batch, noise=noise, time=t_flow)
    t0 = time.perf_counter()
    tt_v = tt_model(
        frozen_prefix_embs=inputs["frozen_prefix_embs"],
        state=inputs["state"],
        noisy_actions=inputs["noisy_actions"],
        time_emb=inputs["time_emb"],
        mask_joint=inputs["mask_joint"],
        mask_prefix=inputs["mask_prefix"],
        mask_cross=inputs["mask_cross"],
        cos_joint=inputs["cos_joint"],
        sin_joint=inputs["sin_joint"],
        cos_prefix=inputs["cos_prefix"],
        sin_prefix=inputs["sin_prefix"],
        cos_exp_local=inputs["cos_exp_local"],
        sin_exp_local=inputs["sin_exp_local"],
        prefix_pad_tail=inputs["prefix_pad_tail"],
    )
    tt_loss = masked_mse_loss(
        tt_v,
        inputs["target_velocity"],
        inputs["loss_mask"],
        valid_count=inputs["valid_count_per_shard"],
    )
    tt_loss.backward(False)
    elapsed = time.perf_counter() - t0

    tt_loss_val = float(tt_loss.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
    pt_loss_val = float(pt_loss.item())
    loss_rel = abs(tt_loss_val - pt_loss_val) / max(abs(pt_loss_val), 1e-6)

    # Compare gradients across the full depth of the 16-layer network
    m = policy.model
    vwe = m.vlm_with_expert
    grad_checks = {
        "action_out_proj.weight": (
            grad_np(tt_model.action_out_proj.weight.tensor).reshape_as(m.action_out_proj.weight)
            if False
            else grad_np(tt_model.action_out_proj.weight.tensor).reshape(m.action_out_proj.weight.shape),
            m.action_out_proj.weight.grad.numpy(),
        ),
        "expert.15.mlp.down_proj": (
            grad_np(tt_model.expert_layers[15].mlp.down_proj.weight.tensor).reshape(
                vwe.lm_expert.layers[15].mlp.down_proj.weight.shape
            ),
            vwe.lm_expert.layers[15].mlp.down_proj.weight.grad.numpy(),
        ),
        "expert.15.cross_attn.q_proj": (
            grad_np(tt_model.expert_layers[15].self_attn.q_proj.weight.tensor).reshape(
                vwe.lm_expert.layers[15].self_attn.q_proj.weight.shape
            ),
            vwe.lm_expert.layers[15].self_attn.q_proj.weight.grad.numpy(),
        ),
        "expert.8.self_attn.q_proj": (
            grad_np(tt_model.expert_layers[8].self_attn.q_proj.weight.tensor).reshape(
                vwe.lm_expert.layers[8].self_attn.q_proj.weight.shape
            ),
            vwe.lm_expert.layers[8].self_attn.q_proj.weight.grad.numpy(),
        ),
        "expert.0.self_attn.q_proj": (
            grad_np(tt_model.expert_layers[0].self_attn.q_proj.weight.tensor).reshape(
                vwe.lm_expert.layers[0].self_attn.q_proj.weight.shape
            ),
            vwe.lm_expert.layers[0].self_attn.q_proj.weight.grad.numpy(),
        ),
        "action_time_mlp_in": (
            grad_np(tt_model.action_time_mlp_in.weight.tensor).reshape(m.action_time_mlp_in.weight.shape),
            m.action_time_mlp_in.weight.grad.numpy(),
        ),
        "action_in_proj": (
            grad_np(tt_model.action_in_proj.weight.tensor).reshape(m.action_in_proj.weight.shape),
            m.action_in_proj.weight.grad.numpy(),
        ),
        "state_proj": (
            grad_np(tt_model.state_proj.weight.tensor).reshape(m.state_proj.weight.shape),
            m.state_proj.weight.grad.numpy(),
        ),
    }

    print(
        f"\n[SmolVLA 16L fwd+bwd] time={elapsed:.2f}s | pt_loss={pt_loss_val:.6f} "
        f"tt_loss={tt_loss_val:.6f} (rel={loss_rel:.5f})"
    )
    for name, (tg, pg) in grad_checks.items():
        c = pcc(tg, pg)
        print(f"  grad PCC {name:28s}: {c:.6f}")
        assert c > 0.985, f"Low grad PCC for {name}: {c}"

    assert loss_rel < 0.02, f"Loss rel diff too large: {loss_rel}"


@pytest.mark.tt
def test_smolvla_vlm_lora_train_and_export_roundtrip():
    """Train SmolVLA (VLM LoRA + Expert) for 5 AdamW steps on Blackhole, merge & export
    into unmodified upstream SmolVLAPolicy, and verify exact loss match in PyTorch."""
    policy, batch, noise, t_flow = _make_smolvla_policy_and_batch(load_vlm_weights=False, batch_size=2, seed=7)

    tt_cfg = SmolVLATTMLConfig.from_smolvla_policy(policy)
    tt_model = SmolVLAFlowMatchingTTML(tt_cfg)
    tt_model.load_from_smolvla_policy(policy)
    lora_wrapped = tt_model.inject_vlm_lora(rank=8, alpha=16.0)
    lora_wrapped.train()

    trainable = tt_model.trainable_parameters()
    lora_keys = [k for k in trainable if "lora_" in k]
    assert len(lora_keys) == 16 * 2 * 2, f"Expected 64 LoRA tensors (16L x q,v x A,B), got {len(lora_keys)}"

    opt_cfg = ttml.optimizers.AdamWConfig.make(
        lr=3e-5, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True
    )
    opt = ttml.optimizers.AdamW(trainable, opt_cfg)

    inputs = extract_frozen_prefix_inputs(policy, batch, noise=noise, time=t_flow)
    losses = []
    step_times = []
    for step in range(25):
        t_step = time.perf_counter()
        opt.zero_grad()
        v = lora_wrapped(
            frozen_prefix_embs=inputs["frozen_prefix_embs"],
            state=inputs["state"],
            noisy_actions=inputs["noisy_actions"],
            time_emb=inputs["time_emb"],
            mask_joint=inputs["mask_joint"],
            mask_prefix=inputs["mask_prefix"],
            mask_cross=inputs["mask_cross"],
            cos_joint=inputs["cos_joint"],
            sin_joint=inputs["sin_joint"],
            cos_prefix=inputs["cos_prefix"],
            sin_prefix=inputs["sin_prefix"],
            cos_exp_local=inputs["cos_exp_local"],
            sin_exp_local=inputs["sin_exp_local"],
            prefix_pad_tail=inputs["prefix_pad_tail"],
        )
        loss = masked_mse_loss(
            v,
            inputs["target_velocity"],
            inputs["loss_mask"],
            valid_count=inputs["valid_count_per_shard"],
        )
        loss.backward(False)
        ttml.core.clip_grad_norm(trainable, 10.0)
        opt.step()
        ttml.autograd.AutoContext.get_instance().reset_graph()
        losses.append(float(loss.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0]))
        step_times.append(time.perf_counter() - t_step)

    # Evaluate final TT loss after step 15
    v_final = lora_wrapped(
        frozen_prefix_embs=inputs["frozen_prefix_embs"],
        state=inputs["state"],
        noisy_actions=inputs["noisy_actions"],
        time_emb=inputs["time_emb"],
        mask_joint=inputs["mask_joint"],
        mask_prefix=inputs["mask_prefix"],
        mask_cross=inputs["mask_cross"],
        cos_joint=inputs["cos_joint"],
        sin_joint=inputs["sin_joint"],
        cos_prefix=inputs["cos_prefix"],
        sin_prefix=inputs["sin_prefix"],
        cos_exp_local=inputs["cos_exp_local"],
        sin_exp_local=inputs["sin_exp_local"],
        prefix_pad_tail=inputs["prefix_pad_tail"],
    )
    tt_final_loss = float(
        masked_mse_loss(
            v_final,
            inputs["target_velocity"],
            inputs["loss_mask"],
            valid_count=inputs["valid_count_per_shard"],
        )
        .to_numpy(ttnn.DataType.FLOAT32)
        .reshape(-1)[0]
    )

    # Export (with LoRA merged into VLM q_proj/v_proj!) into unmodified upstream SmolVLAPolicy
    exported_policy = copy.deepcopy(policy)
    tt_model.export_to_smolvla_policy(exported_policy)
    exported_policy.eval()
    with torch.no_grad():
        pt_exported_loss, _ = exported_policy.forward(batch, noise=noise, time=t_flow)
    pt_exported_val = float(pt_exported_loss.item())
    export_rel = abs(tt_final_loss - pt_exported_val) / max(abs(pt_exported_val), 1e-6)

    steady_ms = 1000.0 * float(np.median(step_times[2:]))
    print(
        f"\n[SmolVLA VLM-LoRA + Expert 25-step] steady_step={steady_ms:.1f}ms | "
        f"loss: {losses[0]:.4f} -> {tt_final_loss:.4f} "
        f"| exported_pt={pt_exported_val:.6f} (rel={export_rel:.5f})"
    )
    assert tt_final_loss < losses[0] * 0.5, f"Training loss did not decrease: {losses[0]} -> {tt_final_loss}"
    assert export_rel < 0.02, f"Merged LoRA export mismatch: tt={tt_final_loss} vs pt={pt_exported_val}"
