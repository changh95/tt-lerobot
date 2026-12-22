"""Milestone 5 Gate A: Full Forward/Backward & Export Parity for Blackhole ``ACTTTML`` vs PyTorch ``ACTPolicy``.

Run on QuietBox 2 chip 0:
  source scripts/tt_env.sh 1chip 0
  pytest tests/test_act_parity.py -v -s
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import ttml
import ttnn

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

from tt_lerobot.models.act_ttml import (
    ACTTTML,
    ACTTTMLConfig,
    act_total_loss,
    backward_act_backbone,
    extract_act_inputs,
)


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    ac = af - af.mean()
    bc = bf - bf.mean()
    denom = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf, atol=1e-5) else 0.0
    return float(np.dot(ac, bc) / denom)


@pytest.fixture(scope="module", autouse=True)
def tt_device():
    ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
    yield
    ttml.close_device_mesh()


@pytest.mark.tt
def test_act_full_forward_backward_parity_and_export():
    torch.manual_seed(42)
    np.random.seed(42)

    cfg = ACTConfig(
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
            "observation.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 96, 96)),
        },
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(2,)),
        },
        chunk_size=32,
        n_action_steps=32,
        dim_model=512,
        n_heads=8,
        dim_feedforward=3200,
        n_encoder_layers=4,
        n_decoder_layers=1,
        n_vae_encoder_layers=4,
        latent_dim=32,
        use_vae=True,
        dropout=0.0,  # Deterministic parity
        kl_weight=10.0,
        pretrained_backbone_weights=None,  # Fast offline init for unit parity
        device="cpu",
    )
    pt_policy = ACTPolicy(cfg).float().train()
    # Freeze ResNet18 backbone so we compare identical Transformer+CVAE gradients
    for p in pt_policy.model.backbone.parameters():
        p.requires_grad_(False)

    bsize = 4
    batch = {
        "observation.state": torch.randn(bsize, 2),
        "observation.image": torch.randn(bsize, 3, 96, 96),
        "action": torch.randn(bsize, cfg.chunk_size, 2),
        "action_is_pad": torch.zeros(bsize, cfg.chunk_size, dtype=torch.bool),
    }
    batch["action_is_pad"][0, -6:] = True
    batch["action_is_pad"][2, -3:] = True

    # Deterministic reparameterization noise shared between PyTorch and Blackhole
    eps_np = np.random.standard_normal((bsize, cfg.latent_dim)).astype(np.float32)
    eps_pt = torch.from_numpy(eps_np)

    orig_randn_like = torch.randn_like
    torch.randn_like = lambda t, *a, **kw: eps_pt.to(dtype=t.dtype, device=t.device) if t.shape == eps_pt.shape else orig_randn_like(t, *a, **kw)
    try:
        pt_loss, pt_dict = pt_policy.forward(dict(batch))
        pt_loss.backward()
    finally:
        torch.randn_like = orig_randn_like

    # Blackhole TTML forward + backward
    tt_cfg = ACTTTMLConfig.from_act_policy(pt_policy)
    tt_model = ACTTTML(tt_cfg)
    tt_model.load_from_act_policy(pt_policy)
    tt_model.train()

    inputs = extract_act_inputs(pt_policy, batch, latent_eps=eps_np, training=True)
    actions_hat, mu, log_sigma_x2 = tt_model(
        state=inputs["state"],
        env_state=inputs["env_state"],
        cam_features=inputs["cam_features"],
        cam_pos_embed=inputs["cam_pos_embed"],
        decoder_zeros=inputs["decoder_zeros"],
        enc_mask=inputs["enc_mask"],
        dec_self_mask=inputs["dec_self_mask"],
        dec_cross_mask=inputs["dec_cross_mask"],
        actions=inputs["actions"],
        vae_mask=inputs["vae_mask"],
        latent_eps=inputs["latent_eps"],
        zero_latent=inputs["zero_latent"],
    )
    tt_total, tt_l1, tt_kld = act_total_loss(
        actions_hat,
        inputs["actions"],
        inputs["loss_mask"],
        inputs["valid_count_per_shard"],
        mu,
        log_sigma_x2,
        latent_dim=cfg.latent_dim,
        kl_weight=cfg.kl_weight,
    )
    tt_total.backward(False)

    tt_total_val = float(tt_total.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
    tt_l1_val = float(tt_l1.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
    tt_kld_val = float(tt_kld.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
    pt_total_val = float(pt_loss.item())

    rel_total = abs(tt_total_val - pt_total_val) / max(abs(pt_total_val), 1e-6)
    rel_l1 = abs(tt_l1_val - pt_dict["l1_loss"]) / max(abs(pt_dict["l1_loss"]), 1e-6)
    rel_kld = abs(tt_kld_val - pt_dict["kld_loss"]) / max(abs(pt_dict["kld_loss"]), 1e-6)
    print(
        f"\n[ACT Parity] total: pt={pt_total_val:.5f} tt={tt_total_val:.5f} (rel={rel_total:.4%}) | "
        f"l1: pt={pt_dict['l1_loss']:.5f} tt={tt_l1_val:.5f} (rel={rel_l1:.4%}) | "
        f"kld: pt={pt_dict['kld_loss']:.5f} tt={tt_kld_val:.5f} (rel={rel_kld:.4%})"
    )
    assert rel_total < 0.03
    assert rel_l1 < 0.02
    assert rel_kld < 0.05

    # Verify gradient PCC across ALL depth blocks (action_head, decoder, encoder, img_proj, CVAE encoder!)
    grad_checks = [
        ("action_head.weight", tt_model.action_head, pt_policy.model.action_head.weight.grad),
        ("decoder.0.linear2", tt_model.decoder_layers[0].linear2, pt_policy.model.decoder.layers[0].linear2.weight.grad),
        ("encoder.3.linear2", tt_model.encoder_layers[3].linear2, pt_policy.model.encoder.layers[3].linear2.weight.grad),
        ("encoder.0.linear1", tt_model.encoder_layers[0].linear1, pt_policy.model.encoder.layers[0].linear1.weight.grad),
        ("encoder_img_proj", tt_model.encoder_img_feat_input_proj, pt_policy.model.encoder_img_feat_input_proj.weight.grad[:, :, 0, 0]),
        ("encoder_latent_proj", tt_model.encoder_latent_input_proj, pt_policy.model.encoder_latent_input_proj.weight.grad),
        ("vae_latent_out_proj", tt_model.vae_encoder_latent_output_proj, pt_policy.model.vae_encoder_latent_output_proj.weight.grad),
        ("vae_enc.0.linear1", tt_model.vae_encoder_layers[0].linear1, pt_policy.model.vae_encoder.layers[0].linear1.weight.grad),
        ("vae_action_in_proj", tt_model.vae_encoder_action_input_proj, pt_policy.model.vae_encoder_action_input_proj.weight.grad),
    ]
    for label, tt_lin, pt_g in grad_checks:
        w_key = next(k for k in tt_lin.parameters() if k.endswith("weight"))
        tt_g = ttnn.to_torch(tt_lin.parameters()[w_key].get_grad()).float().numpy()[0, 0]
        score = _pcc(tt_g, pt_g.detach().cpu().numpy())
        print(f"  grad PCC [{label:22s}] = {score:.6f}")
        assert score > 0.995, f"Grad PCC too low for {label}: {score:.6f}"

    ttml.autograd.AutoContext.get_instance().reset_graph()

    # Verify eval inference parity (zero latent) + 1:1 export roundtrip
    pt_policy.eval()
    tt_model.eval()
    with torch.no_grad():
        pt_eval = pt_policy.predict_action_chunk(dict(batch)).numpy()
    eval_in = extract_act_inputs(pt_policy, batch, training=False)
    with ttml.common.utils.no_grad():
        tt_eval_t, _, _ = tt_model(
            state=eval_in["state"],
            env_state=eval_in["env_state"],
            cam_features=eval_in["cam_features"],
            cam_pos_embed=eval_in["cam_pos_embed"],
            decoder_zeros=eval_in["decoder_zeros"],
            enc_mask=eval_in["enc_mask"],
            dec_self_mask=eval_in["dec_self_mask"],
            dec_cross_mask=eval_in["dec_cross_mask"],
            zero_latent=eval_in["zero_latent"],
        )
    tt_eval = tt_eval_t.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :]
    eval_pcc = _pcc(pt_eval, tt_eval)
    print(f"  eval inference PCC = {eval_pcc:.6f}")
    assert eval_pcc > 0.999

    # Export roundtrip check
    pt_copy = ACTPolicy(cfg).float().eval()
    pt_copy.model.backbone.load_state_dict(pt_policy.model.backbone.state_dict())
    tt_model.export_to_act_policy(pt_copy)
    with torch.no_grad():
        exp_eval = pt_copy.predict_action_chunk(dict(batch)).numpy()
    exp_pcc = _pcc(pt_eval, exp_eval)
    print(f"  exported PyTorch PCC = {exp_pcc:.6f}")
    assert exp_pcc > 0.9999


@pytest.mark.tt
def test_act_hybrid_backbone_gradient_parity():
    """Verify exact gradient flow from Blackhole ACTTTML back into host PyTorch ResNet18 backbone."""
    torch.manual_seed(7)
    np.random.seed(7)

    cfg = ACTConfig(
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
            "observation.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 96, 96)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        chunk_size=16,
        n_action_steps=8,
        dim_model=256,
        n_heads=8,
        dim_feedforward=1024,
        n_encoder_layers=2,
        n_decoder_layers=1,
        n_vae_encoder_layers=2,
        latent_dim=32,
        use_vae=True,
        dropout=0.0,
        kl_weight=1.0,
        pretrained_backbone_weights=None,
        device="cpu",
    )
    pt_ref = ACTPolicy(cfg).float().train()
    pt_hyb = ACTPolicy(cfg).float().train()
    pt_hyb.load_state_dict(pt_ref.state_dict())

    bsize = 4
    batch = {
        "observation.state": torch.randn(bsize, 2),
        "observation.image": torch.randn(bsize, 3, 96, 96),
        "action": torch.randn(bsize, cfg.chunk_size, 2),
        "action_is_pad": torch.zeros(bsize, cfg.chunk_size, dtype=torch.bool),
    }
    eps_np = np.random.standard_normal((bsize, cfg.latent_dim)).astype(np.float32)
    eps_pt = torch.from_numpy(eps_np)

    orig_randn_like = torch.randn_like
    torch.randn_like = lambda t, *a, **kw: eps_pt.to(dtype=t.dtype, device=t.device) if t.shape == eps_pt.shape else orig_randn_like(t, *a, **kw)
    try:
        pt_loss, _ = pt_ref.forward(dict(batch))
        pt_loss.backward()
    finally:
        torch.randn_like = orig_randn_like

    tt_model = ACTTTML(ACTTTMLConfig.from_act_policy(pt_hyb))
    tt_model.load_from_act_policy(pt_hyb)
    tt_model.train()

    inputs = extract_act_inputs(pt_hyb, batch, latent_eps=eps_np, training=True, train_backbone=True)
    actions_hat, mu, log_sigma_x2 = tt_model(
        state=inputs["state"],
        env_state=inputs["env_state"],
        cam_features=inputs["cam_features"],
        cam_pos_embed=inputs["cam_pos_embed"],
        decoder_zeros=inputs["decoder_zeros"],
        enc_mask=inputs["enc_mask"],
        dec_self_mask=inputs["dec_self_mask"],
        dec_cross_mask=inputs["dec_cross_mask"],
        actions=inputs["actions"],
        vae_mask=inputs["vae_mask"],
        latent_eps=inputs["latent_eps"],
        zero_latent=inputs["zero_latent"],
    )
    tt_total, _, _ = act_total_loss(
        actions_hat,
        inputs["actions"],
        inputs["loss_mask"],
        inputs["valid_count_per_shard"],
        mu,
        log_sigma_x2,
        latent_dim=cfg.latent_dim,
        kl_weight=cfg.kl_weight,
    )
    tt_total.backward(False)
    backward_act_backbone(inputs["cam_features"], inputs["pt_fmaps"], chips=1)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    for pname in ("layer4.1.conv2.weight", "layer2.0.conv1.weight", "conv1.weight"):
        ref_g = dict(pt_ref.model.backbone.named_parameters())[pname].grad.detach().numpy()
        hyb_g = dict(pt_hyb.model.backbone.named_parameters())[pname].grad.detach().numpy()
        score = _pcc(ref_g, hyb_g)
        print(f"  hybrid backbone grad PCC [{pname:22s}] = {score:.6f}")
        assert score > 0.998, f"Hybrid backbone grad PCC too low for {pname}: {score:.6f}"

