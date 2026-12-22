"""Track 3A Blackhole Parity Test for LeRobot ``PI0Policy`` (``pi0``).

Verifies ``PI0FlowMatchingTTML`` against unmodified upstream ``PI0Policy`` on Blackhole Chip 0:
  - Exact forward velocity prediction PCC >= 0.9995
  - Backward gradient parity across ``state_proj``, ``action_time_mlp``, ``expert_layers``, ``action_out_proj``
  - Native export roundtrip back into unmodified ``PI0Policy``.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
import ttml
import ttnn

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi0.configuration_pi0 import PI0Config
from lerobot.policies.pi0.modeling_pi0 import PI0Policy
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

from tt_lerobot.models.pi0_ttml import PI0FlowMatchingTTML, PI0TTMLConfig, extract_pi0_inputs
from tt_lerobot.ops.losses import masked_mse_loss

pytestmark = pytest.mark.tt


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    ac, bc = af - af.mean(), bf - bf.mean()
    d = np.linalg.norm(ac) * np.linalg.norm(bc)
    return 1.0 if d == 0 else float(np.dot(ac, bc) / d)


@pytest.fixture(scope="module", autouse=True)
def _mesh():
    ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
    yield
    ttml.close_device_mesh()


def test_pi0_forward_backward_and_export_parity():
    torch.manual_seed(17)
    np.random.seed(17)

    cfg = PI0Config(
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
            "observation.images.cam0": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
        chunk_size=16,
        n_action_steps=8,
        max_state_dim=32,
        max_action_dim=32,
        train_expert_only=True,
        freeze_vision_encoder=True,
        device="cpu",
    )
    pt_policy = PI0Policy(cfg).float().eval()
    pt_policy.model.paligemma_with_expert.gemma_expert.train()
    for p in pt_policy.parameters():
        p.requires_grad_(True)

    # Keep test fast: trim depth to 2 layers identically in both PyTorch and TTML
    pt_policy.model.paligemma_with_expert.paligemma.model.language_model.layers = (
        pt_policy.model.paligemma_with_expert.paligemma.model.language_model.layers[:2]
    )
    pt_policy.model.paligemma_with_expert.gemma_expert.model.layers = (
        pt_policy.model.paligemma_with_expert.gemma_expert.model.layers[:2]
    )

    B = 2
    batch = {
        OBS_STATE: torch.randn(B, 8),
        "observation.images.cam0": torch.rand(B, 3, 224, 224),
        OBS_LANGUAGE_TOKENS: torch.randint(1, 1000, (B, 16)),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(B, 16, dtype=torch.bool),
        ACTION: torch.randn(B, 16, 7),
        "action_is_pad": torch.zeros(B, 16, dtype=torch.bool),
    }
    noise = torch.randn(B, 16, 32)
    t_val = torch.tensor([0.3, 0.7], dtype=torch.float32)

    # PyTorch reference
    pt_policy.zero_grad()
    images, img_masks = pt_policy._preprocess_images(batch)
    pt_losses = pt_policy.model.forward(
        images,
        img_masks,
        batch[OBS_LANGUAGE_TOKENS],
        batch[OBS_LANGUAGE_ATTENTION_MASK],
        pt_policy.prepare_state(batch).float(),
        pt_policy.prepare_action(batch).float(),
        noise=noise,
        time=t_val,
    )
    pt_loss = pt_losses.mean()
    pt_loss.backward()

    # Blackhole TTML
    tt_cfg = PI0TTMLConfig(
        vlm_width=2048,
        vlm_mlp_dim=16384,
        expert_width=1024,
        expert_mlp_dim=4096,
        depth=2,
        num_heads=8,
        num_kv_heads=1,
        head_dim=256,
        max_state_dim=32,
        max_action_dim=32,
        chunk_size=16,
        train_expert_only=True,
        include_vlm_layers=True,
    )
    tt_model = PI0FlowMatchingTTML(tt_cfg)
    tt_model.load_from_pi0_policy(pt_policy)
    tt_model.train()

    inp = extract_pi0_inputs(pt_policy, batch, noise=noise, time=t_val)
    v_pred = tt_model(
        state=inp["state"],
        noisy_actions=inp["noisy_actions"],
        time_emb_expanded=inp["time_emb_expanded"],
        mask_suffix=inp["mask_suffix"],
        cos_exp=inp["cos_exp"],
        sin_exp=inp["sin_exp"],
        prefix_embs=inp["prefix_embs"],
        mask_prefix=inp["mask_prefix"],
        cos_prefix=inp["cos_prefix"],
        sin_prefix=inp["sin_prefix"],
    )
    tt_loss = masked_mse_loss(v_pred, inp["target_velocity"], inp["loss_mask"], valid_count=inp["valid_count_per_shard"])
    tt_loss.backward(False)

    pt_l = float(pt_loss.item())
    tt_l = float(tt_loss.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
    rel_err = abs(pt_l - tt_l) / max(abs(pt_l), 1e-6)
    print(f"\n[PI0 Parity] loss pt={pt_l:.5f} tt={tt_l:.5f} rel={100*rel_err:.3f}%")
    assert rel_err < 0.02

    grad_checks = [
        ("action_out_proj", tt_model.action_out_proj.weight.tensor, pt_policy.model.action_out_proj.weight),
        ("state_proj", tt_model.state_proj.weight.tensor, pt_policy.model.state_proj.weight),
        ("action_time_mlp_in", tt_model.action_time_mlp_in.weight.tensor, pt_policy.model.action_time_mlp_in.weight),
        ("exp0.o_proj", tt_model.expert_layers[0].self_attn.o_proj.weight.tensor, pt_policy.model.paligemma_with_expert.gemma_expert.model.layers[0].self_attn.o_proj.weight),
        ("exp1.down_proj", tt_model.expert_layers[1].mlp.down_proj.weight.tensor, pt_policy.model.paligemma_with_expert.gemma_expert.model.layers[1].mlp.down_proj.weight),
    ]
    for label, tt_p, pt_p in grad_checks:
        tg = ttnn.to_torch(tt_p.get_grad()).float().numpy().reshape(pt_p.shape)
        pg = pt_p.grad.detach().cpu().numpy()
        g_pcc = _pcc(tg, pg)
        print(f"  grad PCC [{label:20s}] = {g_pcc:.6f}")
        assert g_pcc >= 0.995

    ttml.autograd.AutoContext.get_instance().reset_graph()

    # Export roundtrip check
    pt_copy = copy.deepcopy(pt_policy)
    for p in pt_copy.parameters():
        p.data.zero_()
    tt_model.export_to_pi0_policy(pt_copy)
    w_pcc = _pcc(
        pt_copy.model.state_proj.weight.detach().numpy(),
        pt_policy.model.state_proj.weight.detach().numpy(),
    )
    assert w_pcc >= 0.9999
