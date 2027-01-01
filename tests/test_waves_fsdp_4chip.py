"""Live 4-Chip FSDP (1x4) Blackhole Verification across Wave 1, Wave 2, and Wave 3 Policies.

Run on QuietBox 2 (4x Blackhole):
  env -u TT_VISIBLE_DEVICES -u TT_METAL_VISIBLE_DEVICES \
    TT_VISIBLE_DEVICES=0,1,2,3 \
    TT_MESH_GRAPH_DESC_PATH=/home/ttuser/experiments/tt-metal/tt-train/configs/mgd/bh_1_4_line_ring.textproto \
    TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0 \
    .venv/bin/pytest tests/test_waves_fsdp_4chip.py -v
"""

from __future__ import annotations

import os
import types

import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def bh_fsdp_4chip():
    import ttml

    vis = os.environ.get("TT_VISIBLE_DEVICES", "")
    chips = [c for c in vis.split(",") if c.strip()]
    if len(chips) != 4:
        pytest.skip(f"Requires 4-chip FSDP env (TT_VISIBLE_DEVICES=0,1,2,3), got {vis!r}")
    ttml.open_device_mesh(ttml.Mesh((1, 4), ("tp", "fsdp")))
    try:
        mesh = ttml.mesh()
        dp_mapper = mesh.axis_mapper("fsdp", tdim=0)
        yield dp_mapper
    finally:
        ttml.close_device_mesh()


def _to_sharded(arr: np.ndarray, dp_mapper):
    import ttml
    import ttnn

    t = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(arr, dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper
    )
    t.set_requires_grad(False)
    return t


def _run_fsdp_step(tt_m, loss_fn):
    import ttml

    trainable = tt_m.trainable_parameters()
    opt = ttml.optimizers.AdamW(
        trainable, ttml.optimizers.AdamWConfig.make(1e-3, 0.9, 0.999, 1e-8, 0.0)
    )
    opt.zero_grad()
    loss = loss_fn()
    loss.backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    ttml.sync_gradients(trainable)
    opt.step()


@pytest.mark.tt
def test_wave1_eo1_fsdp_4chip(bh_fsdp_4chip):
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLTextConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLTextModel
    from tt_lerobot.models.eo1_ttml import EO1BackboneTTML, EO1TTMLConfig
    from tt_lerobot.models.model_utils import apply_fsdp_to_model
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.losses import masked_mse_loss
    from tt_lerobot.ops.rope import build_hf_rope_cos_sin

    torch.manual_seed(101)
    B, S_p, T, H, A = 4, 8, 6, 128, 8
    tcfg = Qwen2_5_VLTextConfig(
        vocab_size=128, hidden_size=H, intermediate_size=256, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [4, 6, 6]},
    )
    tcfg._attn_implementation = "eager"
    pt_lm = Qwen2_5_VLTextModel(tcfg).float().eval()
    fake_policy = types.SimpleNamespace(
        model=types.SimpleNamespace(
            vlm_backbone=types.SimpleNamespace(
                model=types.SimpleNamespace(language_model=pt_lm),
                lm_head=torch.nn.Linear(H, 128, bias=False),
            ),
            action_in_proj=torch.nn.Linear(A, H),
            action_time_mlp_in=torch.nn.Linear(2 * H, H),
            action_time_mlp_out=torch.nn.Linear(H, H),
            action_out_proj=torch.nn.Sequential(torch.nn.Linear(H, H), torch.nn.SiLU(), torch.nn.Linear(H, A)),
        ),
        config=types.SimpleNamespace(max_action_dim=A, action_act="silu"),
    )
    tt_m = EO1BackboneTTML(EO1TTMLConfig.from_eo1_policy(fake_policy))
    tt_m.load_from_eo1_policy(fake_policy)
    n_sharded = apply_fsdp_to_model(tt_m, mesh_axis="fsdp", reshard_after_forward=True)
    assert n_sharded >= 10, f"Expected FSDP sharding on EO1 layers, got {n_sharded}"
    tt_m.train()

    pref = _to_sharded(np.random.randn(B, 1, S_p, H), bh_fsdp_4chip)
    na = _to_sharded(np.random.randn(B, 1, T, A), bh_fsdp_4chip)
    te = _to_sharded(np.random.randn(B, 1, T, H), bh_fsdp_4chip)
    tgt = _to_sharded(np.random.randn(B, 1, T, A), bh_fsdp_4chip)
    lmask = _to_sharded(np.ones((B, 1, T, A), np.float32), bh_fsdp_4chip)
    mask = make_attention_mask_tensor(np.ones((B, S_p + T, S_p + T), dtype=bool), mapper=bh_fsdp_4chip)
    cos, sin = build_hf_rope_cos_sin(np.tile(np.arange(S_p + T), (B, 1)), H // 4, 10000.0, mapper=bh_fsdp_4chip)

    w_before = pt_lm.layers[0].self_attn.q_proj.weight.detach().clone()
    _run_fsdp_step(tt_m, lambda: masked_mse_loss(tt_m(pref, na, te, mask, cos, sin)[0], tgt, lmask, valid_count=float(T * A)))
    tt_m.export_to_eo1_policy(fake_policy)
    assert torch.isfinite(pt_lm.layers[0].self_attn.q_proj.weight).all()
    assert not torch.allclose(w_before, pt_lm.layers[0].self_attn.q_proj.weight)


@pytest.mark.tt
def test_wave2_nat_vla_and_wall_oss_and_lingbot_vla_v2_fsdp_4chip(bh_fsdp_4chip):
    import ttml
    import ttnn
    from transformers.models.lfm2.configuration_lfm2 import Lfm2Config
    from transformers.models.lfm2.modeling_lfm2 import Lfm2ForCausalLM
    from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
    from transformers.models.qwen2.modeling_qwen2 import Qwen2Model
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig
    from lerobot.policies.lingbot_vla_v2.model_core.qwen2_action_expert import Qwen2TokenMoeBlock
    from lerobot.policies.wall_oss_05.modeling_wall_oss_05 import WallOSS05Decoder
    from tt_lerobot.models.joint_vla_ttml import masked_cross_entropy_loss
    from tt_lerobot.models.lingbot_vla_v2_ttml import LingBotVLAV2ExpertTTML, LingBotVLAV2TTMLConfig
    from tt_lerobot.models.model_utils import apply_fsdp_to_model
    from tt_lerobot.models.nat_vla_ttml import NATVLATTML, NATVLATTMLConfig
    from tt_lerobot.models.wall_oss_05_ttml import WallOSS05MoTTTML, WallOSS05TTMLConfig
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.losses import masked_mse_loss
    from tt_lerobot.ops.rope import build_hf_rope_cos_sin

    torch.manual_seed(102)
    B, S, H = 4, 8, 128

    # 1. NAT-VLA (LFM2 ShortConv + FullAttn) 4-chip FSDP
    lcfg = Lfm2Config(
        vocab_size=128, hidden_size=H, intermediate_size=256, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, conv_L_cache=3, conv_bias=False,
        layer_types=["conv", "full_attention"],
    )
    lcfg._attn_implementation = "eager"
    pt_lm = Lfm2ForCausalLM(lcfg).float().eval()
    pt_lm.lm_head.weight = torch.nn.Parameter(pt_lm.lm_head.weight.detach().clone())
    nat_pol = types.SimpleNamespace(vlm=pt_lm)
    tt_nat = NATVLATTML(NATVLATTMLConfig.from_nat_vla_policy(nat_pol))
    tt_nat.load_from_nat_vla_policy(nat_pol)
    assert apply_fsdp_to_model(tt_nat, mesh_axis="fsdp", reshard_after_forward=True) >= 6
    tt_nat.train()

    emb = _to_sharded(np.random.randn(B, 1, S, H), bh_fsdp_4chip)
    mask = make_attention_mask_tensor(np.broadcast_to(np.tril(np.ones((S, S), bool))[None], (B, S, S)).copy(), mapper=bh_fsdp_4chip)
    cos, sin = build_hf_rope_cos_sin(np.tile(np.arange(S), (B, 1)), H // 4, 10000.0, mapper=bh_fsdp_4chip)
    tgt_ids = ttml.autograd.Tensor.from_numpy(np.random.randint(0, 128, (B, S - 1), dtype=np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, bh_fsdp_4chip)
    tgt_ids.set_requires_grad(False)
    lm_ce = _to_sharded(np.ones((B, 1, S - 1, 1), np.float32), bh_fsdp_4chip)
    w_nat_0 = pt_lm.model.layers[0].conv.in_proj.weight.detach().clone()
    _run_fsdp_step(tt_nat, lambda: masked_cross_entropy_loss(tt_nat(emb, mask, cos, sin, logit_start=0, logit_end=S - 1), tgt_ids, lm_ce, valid_token_count=float(S - 1)))
    tt_nat.export_to_nat_vla_policy(nat_pol)
    assert torch.isfinite(pt_lm.model.layers[0].conv.in_proj.weight).all()
    assert not torch.allclose(w_nat_0, pt_lm.model.layers[0].conv.in_proj.weight)

    # 2. Wall-OSS-0.5 (2-Expert MoT) 4-chip FSDP
    wcfg = Qwen2_5_VLConfig(
        text_config={
            "vocab_size": 64, "hidden_size": H, "intermediate_size": 256,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6, "rope_scaling": {"type": "default", "mrope_section": [4, 6, 6]},
        }
    )
    wcfg.dim_inputs = [H, H]
    wcfg.experts = [{"hidden_size": H, "intermediate_size": 256}, {"hidden_size": H, "intermediate_size": 256}]
    pt_dec = WallOSS05Decoder(wcfg).float().eval()
    wall_pol = types.SimpleNamespace(
        model=types.SimpleNamespace(
            decoder=pt_dec,
            action_preprocessor=types.SimpleNamespace(action_dim=8, action_hidden_size=64, action_proj_back=torch.nn.Linear(H, 8)),
        )
    )
    tt_wall = WallOSS05MoTTTML(WallOSS05TTMLConfig.from_wall_oss_policy(wall_pol))
    tt_wall.load_from_wall_oss_policy(wall_pol)
    assert apply_fsdp_to_model(tt_wall, mesh_axis="fsdp", reshard_after_forward=True) >= 10
    tt_wall.train()

    hv = _to_sharded(np.random.randn(B, 1, 6, H), bh_fsdp_4chip)
    ha = _to_sharded(np.random.randn(B, 1, 6, H), bh_fsdp_4chip)
    tgt_w = _to_sharded(np.random.randn(B, 1, 6, H), bh_fsdp_4chip)
    lm_w = _to_sharded(np.ones((B, 1, 6, H), np.float32), bh_fsdp_4chip)
    m_w = make_attention_mask_tensor(np.ones((B, 12, 12), dtype=bool), mapper=bh_fsdp_4chip)
    cw, sw = build_hf_rope_cos_sin(np.tile(np.arange(12), (B, 1)), 32, 10000.0, mapper=bh_fsdp_4chip)
    w_wall_0 = pt_dec.layers[0].self_attn.qkv_proj_experts[1].weight.detach().clone()
    _run_fsdp_step(tt_wall, lambda: masked_mse_loss(tt_wall(hv, ha, m_w, cw, sw)[1], tgt_w, lm_w, valid_count=float(6 * H)))
    tt_wall.export_to_wall_oss_policy(wall_pol)
    assert torch.isfinite(pt_dec.layers[0].self_attn.qkv_proj_experts[1].weight).all()
    assert not torch.allclose(w_wall_0, pt_dec.layers[0].self_attn.qkv_proj_experts[1].weight)

    # 3. LingBot-VLA v2 (Sparse-MoE) 4-chip FSDP
    qcfg = Qwen2Config(
        vocab_size=64, hidden_size=H, intermediate_size=256, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6,
    )
    qcfg._attn_implementation = "eager"
    qcfg.num_experts = 4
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
    tt_moe = LingBotVLAV2ExpertTTML(LingBotVLAV2TTMLConfig.from_qwen2_moe_expert(pt_exp))
    tt_moe.load_from_expert(pt_exp)
    assert apply_fsdp_to_model(tt_moe, mesh_axis="fsdp", reshard_after_forward=True) >= 16
    tt_moe.train()

    sx = _to_sharded(np.random.randn(B, 1, 6, H), bh_fsdp_4chip)
    tgt_m = _to_sharded(np.random.randn(B, 1, 6, H), bh_fsdp_4chip)
    lm_m = _to_sharded(np.ones((B, 1, 6, H), np.float32), bh_fsdp_4chip)
    m_moe = make_attention_mask_tensor(np.ones((B, 6, 6), dtype=bool), mapper=bh_fsdp_4chip)
    cm, sm = build_hf_rope_cos_sin(np.tile(np.arange(6), (B, 1)), 32, 10000.0, mapper=bh_fsdp_4chip)
    w_moe_0 = pt_exp.layers[0].self_attn.q_proj.weight.detach().clone()
    _run_fsdp_step(tt_moe, lambda: masked_mse_loss(tt_moe(sx, None, [m_moe, m_moe], cm, sm), tgt_m, lm_m, valid_count=float(6 * H)))
    tt_moe.export_to_expert(pt_exp)
    assert torch.isfinite(pt_exp.layers[0].self_attn.q_proj.weight).all()
    assert not torch.allclose(w_moe_0, pt_exp.layers[0].self_attn.q_proj.weight)


@pytest.mark.tt
def test_wave3_wams_lawam_cosmos3_edge_longwam_fsdp_4chip(bh_fsdp_4chip):
    from lerobot.policies.cosmos3.configuration_cosmos3 import Nemotron3DenseVLMoTTextConfig
    from lerobot.policies.cosmos3.modeling_cosmos3 import Nemotron3DenseVLMoTTextModel
    from lerobot.policies.lawam.vlas.flowmatching_expert import (
        ConditionalFlowMatchingConfig,
        ConditionalFlowMatchingHead,
    )
    from lerobot.policies.longwam.configuration_longwam import LongWAMConfig
    from lerobot.policies.longwam.mot_longwam import LongWAMDiT
    from tt_lerobot.models.cosmos3_ttml import Cosmos3MoTTTML, Cosmos3TTMLConfig
    from tt_lerobot.models.lawam_ttml import LaWAMFlowHeadTTML, LaWAMTTMLConfig
    from tt_lerobot.models.longwam_ttml import LongWAMDiTTTML, LongWAMTTMLConfig
    from tt_lerobot.models.model_utils import apply_fsdp_to_model
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.losses import masked_mse_loss
    from tt_lerobot.ops.rope import build_hf_rope_cos_sin, complex_freqs_to_interleaved_cos_sin

    torch.manual_seed(103)
    B, H = 4, 128

    # 1. LaWAM AlternateVLDiT 4-chip FSDP
    fcfg = ConditionalFlowMatchingConfig(
        action_dim=8, hidden_dim=H, num_layers=2, attention_heads=4,
        vlm_dim=128, vision_dim=128, num_vision_tokens=4, use_state=True, state_dim=8,
        num_embodiments=2, interleave_self_attention=True, use_alternate_vldit=False,
        use_action_positional_embeddings=False,
    )
    pt_head = ConditionalFlowMatchingHead(fcfg).float().eval()
    tt_lawam = LaWAMFlowHeadTTML(LaWAMTTMLConfig.from_flow_head(pt_head, embodiment_id=0))
    tt_lawam.load_from_flow_head(pt_head)
    assert apply_fsdp_to_model(tt_lawam, mesh_axis="fsdp", reshard_after_forward=True) >= 10
    tt_lawam.train()

    h_vis = _to_sharded(np.random.randn(B, 1, 8, 128), bh_fsdp_4chip)
    h_vlm = _to_sharded(np.random.randn(B, 1, 4, 128), bh_fsdp_4chip)
    st = _to_sharded(np.random.randn(B, 1, 1, 8), bh_fsdp_4chip)
    na = _to_sharded(np.random.randn(B, 1, 6, 8), bh_fsdp_4chip)
    tp = _to_sharded(np.random.randn(B, 1, 1, 256), bh_fsdp_4chip)
    cm = make_attention_mask_tensor(np.ones((B, 7, 12), dtype=bool), mapper=bh_fsdp_4chip)
    sm = make_attention_mask_tensor(np.ones((B, 7, 7), dtype=bool), mapper=bh_fsdp_4chip)
    tgt_l = _to_sharded(np.random.randn(B, 1, 6, 8), bh_fsdp_4chip)
    lm_l = _to_sharded(np.ones((B, 1, 6, 8), np.float32), bh_fsdp_4chip)
    w_lawam_0 = pt_head.DiT.transformer_blocks[0].attn1.to_q.weight.detach().clone()
    _run_fsdp_step(tt_lawam, lambda: masked_mse_loss(tt_lawam(h_vis, h_vlm, na, tp, cm, cm, sm, state=st), tgt_l, lm_l, valid_count=float(6 * 8)))
    tt_lawam.export_to_flow_head(pt_head)
    assert torch.isfinite(pt_head.DiT.transformer_blocks[0].attn1.to_q.weight).all()
    assert not torch.allclose(w_lawam_0, pt_head.DiT.transformer_blocks[0].attn1.to_q.weight)

    # 2. Cosmos3 Edge (Nemotron3 ReLU² 2-pathway MoT) 4-chip FSDP
    ccfg = Nemotron3DenseVLMoTTextConfig(
        vocab_size=64, hidden_size=H, intermediate_size=256, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=64, hidden_act="relu2",
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [12, 10, 10]},
    )
    ccfg._attn_implementation = "eager"
    pt_c3 = Nemotron3DenseVLMoTTextModel(ccfg).float().eval()
    tt_c3 = Cosmos3MoTTTML(Cosmos3TTMLConfig.from_mot_text_model(pt_c3, include_vfm_heads=False, train_gen_stream_only=False))
    tt_c3.load_from_mot_text_model(pt_c3)
    assert apply_fsdp_to_model(tt_c3, mesh_axis="fsdp", reshard_after_forward=True) >= 16
    tt_c3.train()

    eu = _to_sharded(np.random.randn(B, 1, 6, H), bh_fsdp_4chip)
    eg = _to_sharded(np.random.randn(B, 1, 6, H), bh_fsdp_4chip)
    tg = _to_sharded(np.random.randn(B, 1, 6, H), bh_fsdp_4chip)
    lmg = _to_sharded(np.ones((B, 1, 6, H), np.float32), bh_fsdp_4chip)
    cu, su = build_hf_rope_cos_sin(np.tile(np.arange(6), (B, 1)), 64, 10000.0, mapper=bh_fsdp_4chip)
    cg, sg = build_hf_rope_cos_sin(np.tile(np.arange(6, 12), (B, 1)), 64, 10000.0, mapper=bh_fsdp_4chip)
    mu = make_attention_mask_tensor(np.broadcast_to(np.tril(np.ones((6, 6), bool))[None], (B, 6, 6)).copy(), mapper=bh_fsdp_4chip)
    mg = make_attention_mask_tensor(np.ones((B, 6, 12), dtype=bool), mapper=bh_fsdp_4chip)
    w_c3_0 = pt_c3.layers[0].self_attn.q_proj_gen.weight.detach().clone()
    _run_fsdp_step(tt_c3, lambda: masked_mse_loss(tt_c3(eu, None, None, None, None, cu, su, cg, sg, mu, mg, inputs_embeds_g=eg)[1], tg, lmg, valid_count=float(6 * H)))
    tt_c3.export_to_mot_text_model(pt_c3)
    assert torch.isfinite(pt_c3.layers[0].self_attn.q_proj_gen.weight).all()
    assert not torch.allclose(w_c3_0, pt_c3.layers[0].self_attn.q_proj_gen.weight)

    # 3. LongWAM (Wan2.2 Video + Action mixed DiT) 4-chip FSDP
    lcfg = LongWAMConfig(
        action_dim=8, action_horizon=6, n_action_steps=6, action_hidden_dim=128, action_ffn_dim=256,
        past_obs_steps=0, denoising="cod", imagine_sigma=0.0,
        video_config={
            "patch_size": [1, 2, 2], "num_attention_heads": 2, "attention_head_dim": 64,
            "in_channels": 4, "out_channels": 4, "text_dim": 128, "freq_dim": 64,
            "ffn_dim": 256, "num_layers": 2, "cross_attn_norm": True, "eps": 1e-6, "added_kv_proj_dim": None,
        },
    )
    pt_lw = LongWAMDiT(lcfg).float().eval()
    tt_lw = LongWAMDiTTTML(LongWAMTTMLConfig.from_longwam_dit(pt_lw))
    tt_lw.load_from_longwam_dit(pt_lw)
    assert apply_fsdp_to_model(tt_lw, mesh_axis="fsdp", reshard_after_forward=True) >= 20
    tt_lw.train()

    vt = _to_sharded(np.random.randn(B, 1, 8, 128), bh_fsdp_4chip)
    at = _to_sharded(np.random.randn(B, 1, 6, 8), bh_fsdp_4chip)
    vts = _to_sharded(np.random.randn(B, 1, 8, 64), bh_fsdp_4chip)
    ats = _to_sharded(np.random.randn(B, 1, 1, 64), bh_fsdp_4chip)
    ctx = _to_sharded(np.random.randn(B, 1, 4, 128), bh_fsdp_4chip)
    vc, vs = complex_freqs_to_interleaved_cos_sin(np.ones((B, 8, 64), np.float32), np.zeros((B, 8, 64), np.float32), repeat_pairs=False, mapper=bh_fsdp_4chip)
    ac, as_ = complex_freqs_to_interleaved_cos_sin(np.ones((B, 6, 64), np.float32), np.zeros((B, 6, 64), np.float32), repeat_pairs=False, mapper=bh_fsdp_4chip)
    mm = make_attention_mask_tensor(np.ones((B, 14, 14), dtype=bool), mapper=bh_fsdp_4chip)
    vcm = make_attention_mask_tensor(np.ones((B, 8, 4), dtype=bool), mapper=bh_fsdp_4chip)
    acm = make_attention_mask_tensor(np.ones((B, 6, 4), dtype=bool), mapper=bh_fsdp_4chip)
    tgt_lw = _to_sharded(np.random.randn(B, 1, 6, 8), bh_fsdp_4chip)
    lm_lw = _to_sharded(np.ones((B, 1, 6, 8), np.float32), bh_fsdp_4chip)
    w_lw_0 = pt_lw.action.blocks[0].attn1.to_q.weight.detach().clone()
    _run_fsdp_step(tt_lw, lambda: masked_mse_loss(tt_lw(vt, at, vts, ats, ctx, vc, vs, ac, as_, mm, vcm, acm)[1], tgt_lw, lm_lw, valid_count=float(6 * 8)))
    tt_lw.export_to_longwam_dit(pt_lw)
    assert torch.isfinite(pt_lw.action.blocks[0].attn1.to_q.weight).all()
    assert not torch.allclose(w_lw_0, pt_lw.action.blocks[0].attn1.to_q.weight)
