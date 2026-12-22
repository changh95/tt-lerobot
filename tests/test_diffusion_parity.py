"""Track 3A Gate A: Forward, Backward (including hybrid RGB encoder), & Export Parity for Blackhole ``DiffusionUnet1dTTML``.

Run on QuietBox 2 chip 0:
  source scripts/tt_env.sh 1chip 0
  pytest tests/test_diffusion_parity.py -v -s
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import ttml
import ttnn

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

from tt_lerobot.models.diffusion_ttml import (
    DiffusionTTMLConfig,
    DiffusionUnet1dTTML,
    backward_diffusion_encoder,
    extract_diffusion_inputs,
)
from tt_lerobot.ops.losses import masked_mse_loss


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
def test_diffusion_unet1d_forward_backward_encoder_and_export_parity():
    torch.manual_seed(42)
    np.random.seed(42)

    cfg = DiffusionConfig(
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
            "observation.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 96, 96)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        n_obs_steps=2,
        horizon=16,
        n_action_steps=8,
        down_dims=(128, 256, 512),
        kernel_size=5,
        n_groups=8,
        diffusion_step_embed_dim=64,
        use_film_scale_modulation=True,
        pretrained_backbone_weights=None,
        do_mask_loss_for_padding=True,
        device="cpu",
    )
    pt_ref = DiffusionPolicy(cfg).float().train()
    pt_hyb = DiffusionPolicy(cfg).float().train()
    pt_hyb.load_state_dict(pt_ref.state_dict())

    bsize = 4
    batch = {
        "observation.state": torch.randn(bsize, cfg.n_obs_steps, 2),
        "observation.image": torch.randn(bsize, cfg.n_obs_steps, 3, 96, 96),
        "action": torch.randn(bsize, cfg.horizon, 2),
        "action_is_pad": torch.zeros(bsize, cfg.horizon, dtype=torch.bool),
    }
    batch["action_is_pad"][0, -3:] = True

    eps = torch.randn(bsize, cfg.horizon, 2)
    timesteps = torch.tensor([5, 25, 60, 95], dtype=torch.long)

    # PyTorch reference forward + backward with exact same (eps, timesteps)
    dm = pt_ref.diffusion
    batch_pt = dict(batch)
    batch_pt["observation.images"] = batch["observation.image"].unsqueeze(2)  # [B, n_obs, 1, C, H, W]
    gc_ref = dm._prepare_global_conditioning(batch_pt)
    noisy_ref = dm.noise_scheduler.add_noise(batch_pt["action"], eps, timesteps)
    pred_ref = dm.unet(noisy_ref, timesteps, global_cond=gc_ref)
    mask_ref = (~batch["action_is_pad"]).unsqueeze(-1)
    pt_loss = (((pred_ref - eps) ** 2) * mask_ref).sum() / (mask_ref.sum() * 2)
    pt_loss.backward()

    # Blackhole TTML forward + backward + hybrid RGB encoder backward
    tt_cfg = DiffusionTTMLConfig.from_diffusion_policy(pt_hyb)
    tt_model = DiffusionUnet1dTTML(tt_cfg)
    tt_model.load_from_diffusion_policy(pt_hyb)
    tt_model.train()

    inputs = extract_diffusion_inputs(pt_hyb, batch, eps=eps, timesteps=timesteps, train_encoder=True)
    tt_pred = tt_model(inputs["noisy_actions"], inputs["timestep_sin_emb"], inputs["global_cond"])
    tt_loss = masked_mse_loss(tt_pred, inputs["target"], inputs["loss_mask"], valid_count=inputs["valid_count_per_shard"])
    tt_loss.backward(False)
    backward_diffusion_encoder(inputs["global_cond"], inputs["global_cond_pt"], chips=1)

    tt_pred_np = tt_pred.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :]
    pred_pcc = _pcc(pred_ref.detach().numpy(), tt_pred_np)
    tt_loss_val = float(tt_loss.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
    pt_loss_val = float(pt_loss.item())
    rel_loss = abs(tt_loss_val - pt_loss_val) / max(abs(pt_loss_val), 1e-6)
    print(f"\n[Diffusion Parity] pred_pcc={pred_pcc:.6f} | loss: pt={pt_loss_val:.5f} tt={tt_loss_val:.5f} (rel={rel_loss:.4%})")
    assert pred_pcc > 0.998
    assert rel_loss < 0.02

    # Verify gradients across U-Net depth AND back into DiffusionRgbEncoder!
    grad_checks = [
        ("final_proj", tt_model.final_proj.linear, pt_ref.diffusion.unet.final_conv[1].weight.grad.transpose(1, 2).reshape(2, -1)),
        ("up.0.res1.conv1", tt_model.up_res1[0].conv1.conv.linear, pt_ref.diffusion.unet.up_modules[0][0].conv1.block[0].weight.grad.transpose(1, 2).reshape(256, -1)),
        ("mid.0.conv1", tt_model.mid_blocks[0].conv1.conv.linear, pt_ref.diffusion.unet.mid_modules[0].conv1.block[0].weight.grad.transpose(1, 2).reshape(512, -1)),
        ("down.0.res1.conv1", tt_model.down_res1[0].conv1.conv.linear, pt_ref.diffusion.unet.down_modules[0][0].conv1.block[0].weight.grad.transpose(1, 2).reshape(128, -1)),
        ("step_fc1", tt_model.step_fc1, pt_ref.diffusion.unet.diffusion_step_encoder[1].weight.grad),
    ]
    for label, tt_lin, pt_g in grad_checks:
        w_key = next(k for k in tt_lin.parameters() if k.endswith("weight"))
        tt_g = ttnn.to_torch(tt_lin.parameters()[w_key].get_grad()).float().numpy()[0, 0]
        score = _pcc(tt_g, pt_g.detach().numpy())
        print(f"  grad PCC [{label:18s}] = {score:.6f}")
        assert score > 0.995, f"Grad PCC too low for {label}: {score:.6f}"

    enc_ref_g = pt_ref.diffusion.rgb_encoder[0].out.weight.grad.detach().numpy()
    enc_hyb_g = pt_hyb.diffusion.rgb_encoder[0].out.weight.grad.detach().numpy()
    enc_pcc = _pcc(enc_ref_g, enc_hyb_g)
    print(f"  grad PCC [rgb_encoder.out   ] = {enc_pcc:.6f}")
    assert enc_pcc > 0.998

    ttml.autograd.AutoContext.get_instance().reset_graph()

    # Export roundtrip verification
    pt_copy = DiffusionPolicy(cfg).float().eval()
    pt_copy.diffusion.rgb_encoder.load_state_dict(pt_ref.diffusion.rgb_encoder.state_dict())
    tt_model.export_to_diffusion_policy(pt_copy)
    with torch.no_grad():
        exp_pred = pt_copy.diffusion.unet(noisy_ref, timesteps, global_cond=gc_ref.detach()).numpy()
    exp_pcc = _pcc(pred_ref.detach().numpy(), exp_pred)
    print(f"  exported PyTorch PCC = {exp_pcc:.6f}")
    assert exp_pcc > 0.9999
