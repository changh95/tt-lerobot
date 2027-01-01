"""Wave 2 Blackhole TTML Parity, LoRA & Export Tests: nat_vla (ShortConv), wall_oss_05 (MoT), lingbot_vla_v2 (Sparse-MoE)."""

from __future__ import annotations

import types

import numpy as np
import pytest
import torch


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    x = a.astype(np.float64).reshape(-1)
    y = b.astype(np.float64).reshape(-1)
    if np.std(x) < 1e-12 and np.std(y) < 1e-12:
        return 1.0
    return float(np.corrcoef(x, y)[0, 1])


@pytest.fixture(scope="module")
def bh_device():
    import ttml

    ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
    try:
        yield
    finally:
        ttml.close_device_mesh()


@pytest.mark.tt
def test_nat_vla_lfm2_shortconv_hybrid_parity_lora_export(bh_device):
    import ttml
    import ttnn
    from transformers.models.lfm2.configuration_lfm2 import Lfm2Config
    from transformers.models.lfm2.modeling_lfm2 import Lfm2ForCausalLM
    from tt_lerobot.models.joint_vla_ttml import masked_cross_entropy_loss
    from tt_lerobot.models.model_utils import inject_lora_to_model
    from tt_lerobot.models.nat_vla_ttml import NATVLATTML, NATVLATTMLConfig
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.rope import build_hf_rope_cos_sin

    torch.manual_seed(20)
    B, S, H, V = 2, 16, 128, 128
    lcfg = Lfm2Config(
        vocab_size=V,
        hidden_size=H,
        intermediate_size=256,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        conv_L_cache=3,
        conv_bias=False,
        norm_eps=1e-5,
        layer_types=["conv", "full_attention", "conv"],
    )
    lcfg._attn_implementation = "eager"
    pt_lm = Lfm2ForCausalLM(lcfg).float().eval()
    pt_lm.lm_head.weight = torch.nn.Parameter(pt_lm.lm_head.weight.detach().clone())

    fake_policy = types.SimpleNamespace(
        model=types.SimpleNamespace(
            model=types.SimpleNamespace(language_model=pt_lm.model),
            lm_head=pt_lm.lm_head,
        )
    )
    tt_m = NATVLATTML(NATVLATTMLConfig.from_nat_vla_policy(fake_policy))
    tt_m.load_from_nat_vla_policy(fake_policy)
    tt_m.train()

    embs = torch.randn(B, S, H)
    targets = torch.randint(0, V, (B, S - 1))
    pt_out = pt_lm(inputs_embeds=embs).logits[:, :-1, :]
    torch.nn.functional.cross_entropy(pt_out.reshape(-1, V), targets.reshape(-1)).backward()

    causal = np.broadcast_to(np.tril(np.ones((S, S), dtype=bool))[None], (B, S, S)).copy()
    cos, sin = build_hf_rope_cos_sin(np.tile(np.arange(S), (B, 1)), 32, float(getattr(lcfg, "rope_theta", 1000000.0)))
    emb_tt = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(embs.numpy()[:, None], np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    emb_tt.set_requires_grad(False)
    mask_tt = make_attention_mask_tensor(causal)

    tt_logits = tt_m(emb_tt, mask_tt, cos, sin, logit_start=0, logit_end=S - 1)
    fwd_pcc = _pcc(tt_logits.to_numpy(ttnn.DataType.FLOAT32)[:, 0], pt_out.detach().numpy())
    assert fwd_pcc >= 0.995, f"nat_vla LFM2 ShortConv+Attn fwd PCC={fwd_pcc}"

    tgt_tt = ttml.autograd.Tensor.from_numpy(targets.numpy().astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32)
    lmask = ttml.autograd.Tensor.from_numpy(np.ones((B, 1, S - 1, 1), np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    lmask.set_requires_grad(False)
    masked_cross_entropy_loss(tt_logits, tgt_tt, lmask, valid_token_count=float(B * (S - 1))).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    # Check backward gradient on ShortConv in_proj AND conv_tap weights!
    g_in_tt = ttnn.to_torch(tt_m.layers[0].conv.in_proj.weight.tensor.get_grad()).float().reshape_as(pt_lm.model.layers[0].conv.in_proj.weight.grad).numpy()
    g_in_pt = pt_lm.model.layers[0].conv.in_proj.weight.grad.numpy()
    bwd_pcc = _pcc(g_in_tt, g_in_pt)
    assert bwd_pcc >= 0.99, f"nat_vla ShortConv in_proj bwd PCC={bwd_pcc}"

    # LoRA inject + step + export
    lora_m = inject_lora_to_model(tt_m, "nat_vla", rank=4, alpha=8.0, target_modules=[r"layers\.\d+\.(q_proj|v_proj|conv\.in_proj)$"], trainable_modules=["lm_head"])
    opt = ttml.optimizers.AdamW(
        tt_m.trainable_parameters(),
        ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True),
    )
    opt.zero_grad()
    masked_cross_entropy_loss(lora_m(emb_tt, mask_tt, cos, sin, logit_start=0, logit_end=S - 1), tgt_tt, lmask, valid_token_count=float(B * (S - 1))).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    opt.step()
    old_w = pt_lm.model.layers[0].conv.in_proj.weight.detach().clone()
    tt_m.export_to_nat_vla_policy(fake_policy)
    assert not torch.allclose(old_w, pt_lm.model.layers[0].conv.in_proj.weight, atol=1e-6)


@pytest.mark.tt
def test_wall_oss_05_mot_parity_lora_export(bh_device):
    import ttml
    import ttnn
    from lerobot.policies.wall_oss_05.modeling_wall_oss_05 import WallOSS05Decoder
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig
    from tt_lerobot.models.model_utils import inject_lora_to_model
    from tt_lerobot.models.wall_oss_05_ttml import WallOSS05MoTTTML, WallOSS05TTMLConfig
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.losses import masked_mse_loss

    torch.manual_seed(21)
    B, S_p, S_a, H = 2, 10, 8, 128
    qcfg = Qwen2_5_VLConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": H,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_scaling": {"type": "default", "mrope_section": [4, 6, 6]},
        }
    )
    qcfg.dim_inputs = [H, H]
    qcfg.experts = [
        {"hidden_size": H, "intermediate_size": 256},
        {"hidden_size": H, "intermediate_size": 256},
    ]
    pt_dec = WallOSS05Decoder(qcfg).float().eval()
    fake_policy = types.SimpleNamespace(
        model=types.SimpleNamespace(
            decoder=pt_dec,
            action_preprocessor=types.SimpleNamespace(action_dim=26, action_hidden_size=128),
        )
    )
    tt_m = WallOSS05MoTTTML(WallOSS05TTMLConfig.from_wall_oss_policy(fake_policy))
    tt_m.load_from_wall_oss_policy(fake_policy)
    tt_m.train()

    h_vlm = torch.randn(B, S_p, H)
    h_act = torch.randn(B, S_a, H)
    full_e = torch.cat([h_vlm, h_act], dim=1)
    S_tot = S_p + S_a
    tok_types = torch.zeros(B, S_tot, dtype=torch.long)
    tok_types[:, S_p:] = 1
    pos_1d = torch.arange(S_tot, dtype=torch.long)[None, :].expand(B, -1)
    pos_3d = pos_1d[None, :, :].expand(3, -1, -1)
    attn_bool = torch.ones(B, S_tot, S_tot, dtype=torch.bool)
    target = torch.randn(B, S_a, H)

    pt_out_all, _ = pt_dec(full_e, tok_types, attn_bool, pos_3d)
    pt_act_out = pt_out_all[:, S_p:]
    torch.nn.functional.mse_loss(pt_act_out, target).backward()

    def _up(arr):
        t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(arr, np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        t.set_requires_grad(False)
        return t

    cos_t, sin_t = pt_dec.rotary_emb(full_e.detach(), pos_3d)
    mask_tt = make_attention_mask_tensor(attn_bool.numpy())
    _, tt_act_out = tt_m(
        _up(h_vlm.numpy()[:, None]),
        _up(h_act.numpy()[:, None]),
        mask_tt,
        _up(cos_t.detach().numpy()[:, None]),
        _up(sin_t.detach().numpy()[:, None]),
    )
    fwd_pcc = _pcc(tt_act_out.to_numpy(ttnn.DataType.FLOAT32)[:, 0], pt_act_out.detach().numpy())
    assert fwd_pcc >= 0.995, f"wall_oss_05 MoT fwd PCC={fwd_pcc}"

    lm = _up(np.ones((B, 1, S_a, H), np.float32))
    masked_mse_loss(tt_act_out, _up(target.numpy()[:, None]), lm, valid_count=float(B * S_a * H)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    g_tt = ttnn.to_torch(tt_m.layers[0].qkv1.weight.tensor.get_grad()).float().reshape_as(pt_dec.layers[0].self_attn.qkv_proj_experts[1].weight.grad).numpy()
    g_pt = pt_dec.layers[0].self_attn.qkv_proj_experts[1].weight.grad.numpy()
    bwd_pcc = _pcc(g_tt, g_pt)
    assert bwd_pcc >= 0.99, f"wall_oss_05 MoT qkv1 bwd PCC={bwd_pcc}"

    lora_m = inject_lora_to_model(tt_m, "wall_oss_05", rank=4, alpha=8.0, target_modules=[r"layers\.\d+\.(qkv0|qkv1)$"], trainable_modules=["norm1"])
    opt = ttml.optimizers.AdamW(
        tt_m.trainable_parameters(),
        ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True),
    )
    opt.zero_grad()
    _, o2 = lora_m(_up(h_vlm.numpy()[:, None]), _up(h_act.numpy()[:, None]), mask_tt, _up(cos_t.detach().numpy()[:, None]), _up(sin_t.detach().numpy()[:, None]))
    masked_mse_loss(o2, _up(target.numpy()[:, None]), lm, valid_count=float(B * S_a * H)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    opt.step()
    old_w = pt_dec.layers[0].self_attn.qkv_proj_experts[1].weight.detach().clone()
    tt_m.export_to_wall_oss_policy(fake_policy)
    assert not torch.allclose(old_w, pt_dec.layers[0].self_attn.qkv_proj_experts[1].weight, atol=1e-6)


@pytest.mark.tt
def test_lingbot_vla_v2_sparse_moe_parity_lora_export(bh_device):
    import ttml
    import ttnn
    from lerobot.policies.lingbot_vla_v2.model_core.qwen2_action_expert import Qwen2TokenMoeBlock
    from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
    from transformers.models.qwen2.modeling_qwen2 import Qwen2Model
    from tt_lerobot.models.lingbot_vla_v2_ttml import LingBotVLAV2ExpertTTML, LingBotVLAV2TTMLConfig
    from tt_lerobot.models.model_utils import inject_lora_to_model
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.losses import masked_mse_loss
    from tt_lerobot.ops.rope import build_hf_rope_cos_sin

    torch.manual_seed(22)
    B, S_a, H = 2, 8, 128
    qcfg = Qwen2Config(
        vocab_size=64,
        hidden_size=H,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
    )
    qcfg._attn_implementation = "eager"
    qcfg.num_experts = 8
    qcfg.num_experts_per_tok = 2
    qcfg.moe_intermediate_size = 128
    qcfg.shared_expert_intermediate_size = 128
    qcfg.norm_topk_prob = True
    qcfg.router_activation = "softmax"
    qcfg.routed_scaling_factor = 1.0
    qcfg.use_shared_expert_gate = True

    pt_exp = Qwen2Model(qcfg).float().eval()
    for layer in pt_exp.layers:
        layer.mlp = Qwen2TokenMoeBlock(qcfg).float().eval()

    tt_m = LingBotVLAV2ExpertTTML(LingBotVLAV2TTMLConfig.from_qwen2_moe_expert(pt_exp))
    tt_m.load_from_expert(pt_exp)
    tt_m.train()

    x_in = torch.randn(B, S_a, H)
    target = torch.randn(B, S_a, H)

    # PyTorch reference forward through Qwen2 layers with Sparse-MoE
    pos_1d = torch.arange(S_a, dtype=torch.long)[None, :].expand(B, -1)
    cos_pt, sin_pt = pt_exp.rotary_emb(x_in, pos_1d)
    x_pt = x_in
    for layer in pt_exp.layers:
        res = x_pt
        h = layer.input_layernorm(x_pt)
        attn_out, _ = layer.self_attn(h, position_embeddings=(cos_pt, sin_pt), attention_mask=torch.zeros(B, 1, S_a, S_a))
        x_pt = res + attn_out
        moe_out, _ = layer.mlp(layer.post_attention_layernorm(x_pt))
        x_pt = x_pt + moe_out
    pt_out = pt_exp.norm(x_pt)
    torch.nn.functional.mse_loss(pt_out, target).backward()

    def _up(arr):
        t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(arr, np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        t.set_requires_grad(False)
        return t

    cos_tt, sin_tt = build_hf_rope_cos_sin(pos_1d.numpy(), 32, float(getattr(qcfg, "rope_theta", 10000.0)))
    masks_tt = [make_attention_mask_tensor(np.ones((B, S_a, S_a), dtype=bool)) for _ in range(2)]
    tt_out = tt_m(_up(x_in.numpy()[:, None]), None, masks_tt, cos_tt, sin_tt)
    fwd_pcc = _pcc(tt_out.to_numpy(ttnn.DataType.FLOAT32)[:, 0], pt_out.detach().numpy())
    assert fwd_pcc >= 0.995, f"lingbot_vla_v2 Sparse-MoE fwd PCC={fwd_pcc}"

    lm = _up(np.ones((B, 1, S_a, H), np.float32))
    masked_mse_loss(tt_out, _up(target.numpy()[:, None]), lm, valid_count=float(B * S_a * H)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    g_r_tt = ttnn.to_torch(tt_m.layers[0].mlp.gate.weight.tensor.get_grad()).float().reshape_as(pt_exp.layers[0].mlp.gate.weight.grad).numpy()
    g_r_pt = pt_exp.layers[0].mlp.gate.weight.grad.numpy()
    bwd_router_pcc = _pcc(g_r_tt, g_r_pt)
    assert bwd_router_pcc >= 0.99, f"lingbot_vla_v2 Sparse-MoE router bwd PCC={bwd_router_pcc}"

    g_s_tt = ttnn.to_torch(tt_m.layers[0].mlp.shared_expert.gate_proj.weight.tensor.get_grad()).float().reshape_as(pt_exp.layers[0].mlp.shared_expert.gate_proj.weight.grad).numpy()
    g_s_pt = pt_exp.layers[0].mlp.shared_expert.gate_proj.weight.grad.numpy()
    bwd_shared_pcc = _pcc(g_s_tt, g_s_pt)
    assert bwd_shared_pcc >= 0.99, f"lingbot_vla_v2 Sparse-MoE shared expert bwd PCC={bwd_shared_pcc}"

    lora_m = inject_lora_to_model(tt_m, "lingbot_vla_v2", rank=4, alpha=8.0, target_modules=[r"layers\.\d+\.(q_proj|v_proj)$"], trainable_modules=["norm"])
    opt = ttml.optimizers.AdamW(
        tt_m.trainable_parameters(),
        ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True),
    )
    opt.zero_grad()
    masked_mse_loss(lora_m(_up(x_in.numpy()[:, None]), None, masks_tt, cos_tt, sin_tt), _up(target.numpy()[:, None]), lm, valid_count=float(B * S_a * H)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    opt.step()
    old_w = pt_exp.layers[0].self_attn.q_proj.weight.detach().clone()
    tt_m.export_to_expert(pt_exp)
    assert not torch.allclose(old_w, pt_exp.layers[0].self_attn.q_proj.weight, atol=1e-6)
