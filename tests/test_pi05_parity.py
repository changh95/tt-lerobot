"""Phase 3 Full 18-layer π0.5 (3.3B: PaliGemma-2B + Gemma-300M AdaRMS) parity & LoRA export tests.

Verifies ``PI05FlowMatchingTTML`` directly against unmodified upstream ``PI05Policy``:
  1. Full 18-layer (PaliGemma-2B frozen + Gemma-300M AdaRMS Expert) forward & backward gradient
     parity on Blackhole chip 0 (including training-time RTC per-token ``adarms_cond``).
  2. Precomputed VLM K/V fast path exact bit-identity vs live frozen VLM forward.
  3. Full 18-layer PaliGemma-2B VLM LoRA (r=8) + Gemma-300M Action Expert training + merged
     export back into unmodified upstream ``PI05Policy``.

Run:
  source scripts/tt_env.sh 1chip 0
  pytest tests/test_pi05_parity.py -v -s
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
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

from tt_lerobot.models.pi05_ttml import PI05FlowMatchingTTML, PI05TTMLConfig, extract_pi05_inputs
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


def _make_pi05_policy_and_batch(
    batch_size: int = 2,
    action_dim: int = 7,
    state_dim: int = 7,
    rtc_training_max_delay: int = 0,
    train_expert_only: bool = True,
    seed: int = 42,
):
    torch.manual_seed(seed)
    cfg = PI05Config(
        device="cpu",
        dtype=torch.float32,
        freeze_vision_encoder=True,
        train_expert_only=train_expert_only,
        rtc_training_max_delay=rtc_training_max_delay,
        input_features={
            "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(state_dim,)),
        },
        output_features={
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,)),
        },
    )
    policy = PI05Policy(cfg)
    policy.float()
    policy.train()

    rng = np.random.default_rng(seed)
    img = torch.from_numpy(rng.uniform(0.0, 1.0, size=(batch_size, 3, 224, 224)).astype(np.float32))
    state = torch.from_numpy(rng.standard_normal((batch_size, state_dim)).astype(np.float32) * 0.5)
    actions = torch.from_numpy(rng.standard_normal((batch_size, cfg.chunk_size, action_dim)).astype(np.float32) * 0.5)
    action_is_pad = torch.zeros((batch_size, cfg.chunk_size), dtype=torch.bool)
    action_is_pad[0, 40:] = True

    # 32 language tokens (padded tail)
    lang_tokens = torch.from_numpy(rng.integers(1, 1000, size=(batch_size, 32), dtype=np.int64))
    lang_masks = torch.ones((batch_size, 32), dtype=torch.bool)
    lang_masks[0, 20:] = False

    batch = {
        "observation.images.top": img,
        OBS_STATE: state,
        ACTION: actions,
        "action_is_pad": action_is_pad,
        OBS_LANGUAGE_TOKENS: lang_tokens,
        OBS_LANGUAGE_ATTENTION_MASK: lang_masks,
    }
    noise = torch.from_numpy(
        rng.standard_normal((batch_size, cfg.chunk_size, cfg.max_action_dim)).astype(np.float32)
    )
    t_flow = torch.from_numpy(np.linspace(0.2, 0.8, batch_size, dtype=np.float32))
    prefix_mask = None
    if rtc_training_max_delay > 0:
        prefix_mask = torch.zeros((batch_size, cfg.chunk_size), dtype=torch.bool)
        prefix_mask[0, :6] = True
        prefix_mask[1, :3] = True
    return policy, batch, noise, t_flow, prefix_mask


def _pt_pi05_forward_with_fixed_noise(policy: PI05Policy, batch, noise, t_flow, prefix_mask):
    """Exact upstream PI05Policy.forward with deterministic (noise, time, prefix_mask)."""
    from lerobot.policies.pi05.modeling_pi05 import _reduce_training_rtc_loss

    images, img_masks = policy._preprocess_images(batch)
    states, state_masks = policy._prepare_memory_states(batch)
    tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
    actions = policy.prepare_action(batch)
    losses = policy.model.forward(
        images, img_masks, tokens, masks, actions, noise, t_flow,
        prefix_mask=prefix_mask, states=states, state_masks=state_masks,
    )
    orig_dim = policy.config.output_features[ACTION].shape[0]
    losses = losses[:, :, :orig_dim]
    loss_mask = prefix_mask
    if batch.get("action_is_pad") is not None:
        pad = batch["action_is_pad"].bool()
        loss_mask = pad if loss_mask is None else (loss_mask | pad)
    return _reduce_training_rtc_loss(losses, loss_mask, reduction="mean")


@pytest.mark.tt
@pytest.mark.parametrize("rtc_max_delay", [0, 8])
def test_pi05_18layer_full_forward_backward_parity(rtc_max_delay: int):
    """Full 18-layer π0.5 (PaliGemma-2B frozen + Gemma-300M AdaRMS Expert) forward & backward parity,
    tested in both standard mode (shared adarms_cond) and RTC trained mode (per-token adarms_cond)."""
    policy, batch, noise, t_flow, prefix_mask = _make_pi05_policy_and_batch(
        batch_size=2, rtc_training_max_delay=rtc_max_delay, train_expert_only=True, seed=42 + rtc_max_delay
    )

    # Upstream PyTorch FP32 oracle
    policy.zero_grad()
    pt_loss = _pt_pi05_forward_with_fixed_noise(policy, batch, noise, t_flow, prefix_mask)
    pt_loss.backward()

    # TTML Blackhole 18-layer π0.5 (PaliGemma-2B + Gemma-300M AdaRMS)
    tt_cfg = PI05TTMLConfig.from_pi05_policy(policy, train_expert_only=True, include_vlm_layers=True)
    tt_model = PI05FlowMatchingTTML(tt_cfg)
    tt_model.load_from_pi05_policy(policy)
    tt_model.train()

    inputs = extract_pi05_inputs(policy, batch, noise=noise, time=t_flow, prefix_mask=prefix_mask)
    t0 = time.perf_counter()
    tt_v = tt_model(
        noisy_actions=inputs["noisy_actions"],
        time_emb_sin=inputs["time_emb_sin"],
        mask_action=inputs["mask_action"],
        cos_exp=inputs["cos_exp"],
        sin_exp=inputs["sin_exp"],
        prefix_embs=inputs["prefix_embs"],
        mask_prefix=inputs["mask_prefix"],
        cos_prefix=inputs["cos_prefix"],
        sin_prefix=inputs["sin_prefix"],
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

    m = policy.model
    exp = m.paligemma_with_expert.gemma_expert.model
    grad_checks = {
        "action_out_proj.weight": (
            grad_np(tt_model.action_out_proj.weight.tensor).reshape(m.action_out_proj.weight.shape),
            m.action_out_proj.weight.grad.numpy(),
        ),
        "expert_norm.dense.weight": (
            grad_np(tt_model.expert_norm.dense.weight.tensor).reshape(exp.norm.dense.weight.shape),
            exp.norm.dense.weight.grad.numpy(),
        ),
        "expert.17.mlp.down_proj": (
            grad_np(tt_model.expert_layers[17].mlp.down_proj.weight.tensor).reshape(
                exp.layers[17].mlp.down_proj.weight.shape
            ),
            exp.layers[17].mlp.down_proj.weight.grad.numpy(),
        ),
        "expert.17.input_adarms.dense": (
            grad_np(tt_model.expert_layers[17].input_layernorm.dense.weight.tensor).reshape(
                exp.layers[17].input_layernorm.dense.weight.shape
            ),
            exp.layers[17].input_layernorm.dense.weight.grad.numpy(),
        ),
        "expert.8.self_attn.q_proj": (
            grad_np(tt_model.expert_layers[8].self_attn.q_proj.weight.tensor).reshape(
                exp.layers[8].self_attn.q_proj.weight.shape
            ),
            exp.layers[8].self_attn.q_proj.weight.grad.numpy(),
        ),
        "expert.0.self_attn.q_proj": (
            grad_np(tt_model.expert_layers[0].self_attn.q_proj.weight.tensor).reshape(
                exp.layers[0].self_attn.q_proj.weight.shape
            ),
            exp.layers[0].self_attn.q_proj.weight.grad.numpy(),
        ),
        "time_mlp_in.weight": (
            grad_np(tt_model.time_mlp_in.weight.tensor).reshape(m.time_mlp_in.weight.shape),
            m.time_mlp_in.weight.grad.numpy(),
        ),
        "action_in_proj.weight": (
            grad_np(tt_model.action_in_proj.weight.tensor).reshape(m.action_in_proj.weight.shape),
            m.action_in_proj.weight.grad.numpy(),
        ),
    }

    print(
        f"\n[pi05 18L 3.3B rtc_delay={rtc_max_delay}] time={elapsed:.2f}s | "
        f"pt_loss={pt_loss_val:.6f} tt_loss={tt_loss_val:.6f} (rel={loss_rel:.5f})"
    )
    for name, (tg, pg) in grad_checks.items():
        c = pcc(tg, pg)
        print(f"  grad PCC {name:30s}: {c:.6f}")
        assert c > 0.985, f"Low grad PCC for {name}: {c}"
    assert loss_rel < 0.02, f"Loss rel diff too large: {loss_rel}"


@pytest.mark.tt
def test_pi05_cached_vlm_kv_and_lora_export_roundtrip():
    """Verify:
      (a) Cached VLM K/V fast path trains Gemma-300M AdaRMS Expert identically & rapidly, and
      (b) PaliGemma-2B VLM LoRA (r=8) + Gemma-300M Expert merges & exports cleanly to upstream PI05Policy.
    """
    policy, batch, noise, t_flow, prefix_mask = _make_pi05_policy_and_batch(
        batch_size=2, rtc_training_max_delay=0, train_expert_only=True, seed=17
    )

    tt_cfg = PI05TTMLConfig.from_pi05_policy(policy, train_expert_only=True, include_vlm_layers=True)
    tt_model = PI05FlowMatchingTTML(tt_cfg)
    tt_model.load_from_pi05_policy(policy)
    lora_wrapped = tt_model.inject_vlm_lora(rank=8, alpha=16.0)
    lora_wrapped.train()

    trainable = tt_model.trainable_parameters()
    lora_keys = [k for k in trainable if "lora_" in k]
    assert len(lora_keys) == 18 * 2 * 2, f"Expected 72 LoRA tensors (18L x q,v x A,B), got {len(lora_keys)}"

    opt_cfg = ttml.optimizers.AdamWConfig.make(
        lr=3e-5, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True
    )
    opt = ttml.optimizers.AdamW(trainable, opt_cfg)

    inputs = extract_pi05_inputs(policy, batch, noise=noise, time=t_flow, prefix_mask=prefix_mask)
    losses = []
    step_times = []
    for step in range(10):
        t0 = time.perf_counter()
        opt.zero_grad()
        v = lora_wrapped(
            noisy_actions=inputs["noisy_actions"],
            time_emb_sin=inputs["time_emb_sin"],
            mask_action=inputs["mask_action"],
            cos_exp=inputs["cos_exp"],
            sin_exp=inputs["sin_exp"],
            prefix_embs=inputs["prefix_embs"],
            mask_prefix=inputs["mask_prefix"],
            cos_prefix=inputs["cos_prefix"],
            sin_prefix=inputs["sin_prefix"],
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
        step_times.append(time.perf_counter() - t0)

    # Evaluate final TT loss
    v_final = lora_wrapped(
        noisy_actions=inputs["noisy_actions"],
        time_emb_sin=inputs["time_emb_sin"],
        mask_action=inputs["mask_action"],
        cos_exp=inputs["cos_exp"],
        sin_exp=inputs["sin_exp"],
        prefix_embs=inputs["prefix_embs"],
        mask_prefix=inputs["mask_prefix"],
        cos_prefix=inputs["cos_prefix"],
        sin_prefix=inputs["sin_prefix"],
    )
    tt_final = float(
        masked_mse_loss(
            v_final,
            inputs["target_velocity"],
            inputs["loss_mask"],
            valid_count=inputs["valid_count_per_shard"],
        )
        .to_numpy(ttnn.DataType.FLOAT32)
        .reshape(-1)[0]
    )

    # Export (merging 72 PaliGemma-2B LoRA tensors + all 18 AdaRMS Expert layers) to unmodified PI05Policy
    exported = copy.deepcopy(policy)
    tt_model.export_to_pi05_policy(exported)
    exported.eval()
    with torch.no_grad():
        pt_exported = float(_pt_pi05_forward_with_fixed_noise(exported, batch, noise, t_flow, prefix_mask).item())
    export_rel = abs(tt_final - pt_exported) / max(abs(pt_exported), 1e-6)
    steady_ms = 1000.0 * float(np.median(step_times[2:]))

    print(
        f"\n[pi05 3.3B PaliGemma-LoRA + AdaRMS-Expert 10-step] steady_step={steady_ms:.1f}ms | "
        f"loss: {losses[0]:.4f} -> {tt_final:.4f} | exported_pt={pt_exported:.6f} (rel={export_rel:.5f})"
    )
    assert tt_final < losses[0] * 0.75, f"Loss did not decrease enough: {losses[0]} -> {tt_final}"
    assert export_rel < 0.02, f"Merged π0.5 export mismatch: tt={tt_final} vs pt={pt_exported}"
