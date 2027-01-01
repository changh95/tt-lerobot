"""Wave 1 Blackhole TTML Parity, LoRA & Export Tests: pi0_fast, dm05, evo1, molmoact2, eo1."""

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
def test_pi0_fast_ttml_parity_lora_export(bh_device):
    import ttml
    import ttnn
    from transformers.models.gemma.configuration_gemma import GemmaConfig
    from transformers.models.gemma.modeling_gemma import GemmaForCausalLM
    from tt_lerobot.models.joint_vla_ttml import masked_cross_entropy_loss
    from tt_lerobot.models.pi0_fast_ttml import PI0FastTTML, PI0FastTTMLConfig
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.rope import build_hf_rope_cos_sin

    torch.manual_seed(10)
    B, S, H, V = 2, 16, 128, 128
    g_cfg = GemmaConfig(
        vocab_size=V,
        hidden_size=H,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rms_norm_eps=1e-6,
    )
    g_cfg._attn_implementation = "eager"
    pt_lm = GemmaForCausalLM(g_cfg).float().eval()
    pt_lm.lm_head.weight = torch.nn.Parameter(pt_lm.lm_head.weight.detach().clone())

    fake_policy = types.SimpleNamespace(
        model=types.SimpleNamespace(
            paligemma_with_expert=types.SimpleNamespace(
                paligemma=types.SimpleNamespace(
                    model=types.SimpleNamespace(language_model=pt_lm.model),
                    lm_head=pt_lm.lm_head,
                )
            )
        )
    )
    tt_m = PI0FastTTML(PI0FastTTMLConfig.from_pi0_fast_policy(fake_policy))
    tt_m.load_from_pi0_fast_policy(fake_policy)
    tt_m.train()

    embs = torch.randn(B, S, H)
    targets = torch.randint(0, V, (B, S - 1))
    pt_out = pt_lm(inputs_embeds=embs).logits[:, :-1, :]
    pt_loss = torch.nn.functional.cross_entropy(pt_out.reshape(-1, V), targets.reshape(-1))
    pt_loss.backward()

    causal = np.broadcast_to(np.tril(np.ones((S, S), dtype=bool))[None], (B, S, S)).copy()
    cos, sin = build_hf_rope_cos_sin(np.tile(np.arange(S), (B, 1)), 32, 10_000.0)
    emb_tt = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(embs.numpy()[:, None, :, :], np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    )
    emb_tt.set_requires_grad(False)
    mask_tt = make_attention_mask_tensor(causal)

    tt_logits = tt_m(emb_tt, mask_tt, cos, sin, logit_start=0, logit_end=S - 1)
    fwd_pcc = _pcc(tt_logits.to_numpy(ttnn.DataType.FLOAT32)[:, 0], pt_out.detach().numpy())
    assert fwd_pcc >= 0.995, f"pi0_fast fwd PCC={fwd_pcc}"

    tgt_tt = ttml.autograd.Tensor.from_numpy(targets.numpy().astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32)
    lmask = ttml.autograd.Tensor.from_numpy(np.ones((B, 1, S - 1, 1), np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    lmask.set_requires_grad(False)
    tt_loss = masked_cross_entropy_loss(tt_logits, tgt_tt, lmask, valid_token_count=float(B * (S - 1)))
    tt_loss.backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    g_tt = ttnn.to_torch(tt_m.vlm_layers[0].self_attn.q_proj.weight.tensor.get_grad()).float().reshape_as(pt_lm.model.layers[0].self_attn.q_proj.weight.grad).numpy()
    g_pt = pt_lm.model.layers[0].self_attn.q_proj.weight.grad.numpy()
    bwd_pcc = _pcc(g_tt, g_pt)
    assert bwd_pcc >= 0.99, f"pi0_fast bwd PCC={bwd_pcc}"

    lora_m = tt_m.inject_vlm_lora(rank=4, alpha=8.0)
    opt = ttml.optimizers.AdamW(
        tt_m.trainable_parameters(),
        ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True),
    )
    opt.zero_grad()
    l2 = masked_cross_entropy_loss(lora_m(emb_tt, mask_tt, cos, sin, logit_start=0, logit_end=S - 1), tgt_tt, lmask, valid_token_count=float(B * (S - 1)))
    l2.backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    opt.step()
    old_w = pt_lm.model.layers[0].self_attn.q_proj.weight.detach().clone()
    tt_m.export_to_pi0_fast_policy(fake_policy)
    assert not torch.allclose(old_w, pt_lm.model.layers[0].self_attn.q_proj.weight, atol=1e-6)


@pytest.mark.tt
def test_dm05_ttml_parity_lora_export(bh_device):
    import ttml
    import ttnn
    from lerobot.policies.dm05.core.modeling import DM05ActionExpert, build_action_adarms_cond, posemb_sincos
    from transformers.models.gemma3.configuration_gemma3 import Gemma3TextConfig
    from transformers.models.gemma3.modeling_gemma3 import Gemma3TextModel
    from tt_lerobot.models.dm05_ttml import DM05ActionExpertTTML, DM05TTMLConfig
    from tt_lerobot.models.model_utils import inject_lora_to_model
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.losses import masked_mse_loss

    torch.manual_seed(11)
    B, S_p, S_a, H, D_a = 2, 10, 8, 128, 14
    tcfg = Gemma3TextConfig(
        vocab_size=32,
        hidden_size=H,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        query_pre_attn_scalar=64,
        rms_norm_eps=1e-6,
        sliding_window=128,
        layer_types=["sliding_attention", "full_attention"],
    )
    tcfg._attn_implementation = "eager"
    base_tm = Gemma3TextModel(tcfg).float()
    ae = DM05ActionExpert(base_tm, rotary_config=tcfg, action_attn_implementation="eager").float().eval()
    act_in = torch.nn.Linear(D_a, H).float()
    t_in = torch.nn.Linear(H, H).float()
    t_out = torch.nn.Linear(H, H).float()
    act_out = torch.nn.Linear(H, D_a).float()

    fake_policy = types.SimpleNamespace(
        model=types.SimpleNamespace(
            action_expert=ae,
            action_in_proj=act_in,
            time_mlp_in=t_in,
            time_mlp_out=t_out,
            action_out_proj=act_out,
        ),
        config=types.SimpleNamespace(chunk_size=S_a),
    )
    tt_m = DM05ActionExpertTTML(DM05TTMLConfig.from_dm05_policy(fake_policy))
    tt_m.load_from_dm05_policy(fake_policy)
    tt_m.train()

    noisy_a = torch.randn(B, S_a, D_a)
    t_val = torch.tensor([0.3, 0.7], dtype=torch.float32)
    target = torch.randn(B, S_a, D_a)
    pk = tuple(torch.randn(B, 2, S_p, 32) for _ in range(2))
    pv = tuple(torch.randn(B, 2, S_p, 32) for _ in range(2))
    pos = torch.arange(S_p, S_p + S_a, dtype=torch.long)[None, :].expand(B, -1)
    mask_4d = torch.zeros(B, 1, S_a, S_p + S_a, dtype=torch.float32)

    suf = act_in(noisy_a)
    cond = build_action_adarms_cond(action_in_proj=act_in, time_mlp_in=t_in, time_mlp_out=t_out, time=t_val, dtype=torch.float32)
    pt_h = ae(suffix_embeds=suf, attention_mask=mask_4d, position_ids=pos, prefix_cache_keys=pk, prefix_cache_values=pv, adarms_cond=cond)
    pt_out = act_out(pt_h)
    torch.nn.functional.mse_loss(pt_out, target).backward()

    def _up(arr):
        t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(arr, np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        t.set_requires_grad(False)
        return t

    t_sin = posemb_sincos(t_val, H, max_period=4.0).float()
    cos_l, sin_l = [], []
    dummy_q = torch.zeros(B, 1, S_a, 32)
    for idx in range(2):
        c_t, s_t = ae.rotary_emb(dummy_q, pos, layer_type=ae.layer_types[idx])
        cos_l.append(_up(c_t.numpy()[:, None, :, :]))
        sin_l.append(_up(s_t.numpy()[:, None, :, :]))
    pkv_tt = [(_up(pk[i].numpy()), _up(pv[i].numpy())) for i in range(2)]
    masks_tt = [make_attention_mask_tensor(np.ones((B, S_a, S_p + S_a), dtype=bool)) for _ in range(2)]

    tt_out = tt_m(_up(noisy_a.numpy()[:, None]), _up(t_sin.numpy()[:, None, None]), pkv_tt, masks_tt, cos_l, sin_l)
    fwd_pcc = _pcc(tt_out.to_numpy(ttnn.DataType.FLOAT32)[:, 0], pt_out.detach().numpy())
    assert fwd_pcc >= 0.995, f"dm05 fwd PCC={fwd_pcc}"

    lm = _up(np.ones((B, 1, S_a, D_a), np.float32))
    masked_mse_loss(tt_out, _up(target.numpy()[:, None]), lm, valid_count=float(B * S_a * D_a)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    g_tt = ttnn.to_torch(tt_m.layers[0].q_proj.weight.tensor.get_grad()).float().reshape_as(ae.layers[0].self_attn.q_proj.weight.grad).numpy()
    g_pt = ae.layers[0].self_attn.q_proj.weight.grad.numpy()
    bwd_pcc = _pcc(g_tt, g_pt)
    assert bwd_pcc >= 0.99, f"dm05 bwd PCC={bwd_pcc}"

    lora_m = inject_lora_to_model(tt_m, "dm05", rank=4, alpha=8.0, target_modules=[r"layers\.\d+\.(q_proj|v_proj)$"], trainable_modules=["action_out_proj"])
    opt = ttml.optimizers.AdamW(
        tt_m.trainable_parameters(),
        ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True),
    )
    opt.zero_grad()
    masked_mse_loss(lora_m(_up(noisy_a.numpy()[:, None]), _up(t_sin.numpy()[:, None, None]), pkv_tt, masks_tt, cos_l, sin_l), _up(target.numpy()[:, None]), lm, valid_count=float(B * S_a * D_a)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    opt.step()
    old_w = ae.layers[0].self_attn.q_proj.weight.detach().clone()
    tt_m.export_to_dm05_policy(fake_policy)
    assert not torch.allclose(old_w, ae.layers[0].self_attn.q_proj.weight, atol=1e-6)


@pytest.mark.tt
def test_evo1_ttml_parity_lora_export(bh_device):
    import ttml
    import ttnn
    from lerobot.policies.evo1.flow_matching import FlowmatchingActionHead
    from tt_lerobot.models.evo1_ttml import Evo1FlowHeadTTML, Evo1TTMLConfig
    from tt_lerobot.models.model_utils import inject_lora_to_model
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.losses import masked_mse_loss

    torch.manual_seed(12)
    B, H_seq, D_a, D_s, E, T_ctx = 2, 8, 7, 8, 128, 12
    pt_ah = FlowmatchingActionHead(
        embed_dim=E,
        hidden_dim=128,
        action_dim=H_seq * D_a,
        horizon=H_seq,
        per_action_dim=D_a,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
        num_categories=2,
        state_dim=D_s,
    ).float().eval()
    fake_policy = types.SimpleNamespace(model=types.SimpleNamespace(action_head=pt_ah))
    tt_m = Evo1FlowHeadTTML(Evo1TTMLConfig.from_evo1_policy(fake_policy, embodiment_id=1))
    tt_m.load_from_evo1_policy(fake_policy)
    tt_m.train()

    fused = torch.randn(B, T_ctx, E)
    state = torch.randn(B, D_s)
    noisy_seq = torch.randn(B, H_seq, D_a)
    t_idx = torch.tensor([250, 750], dtype=torch.long)
    emb_id = torch.full((B,), 1, dtype=torch.long)
    target = torch.randn(B, H_seq * D_a)

    # PyTorch reference
    ctx_pt, _, _ = pt_ah._prepare_context(fused, state, emb_id, None)
    time_emb = pt_ah.time_pos_enc(1000)[:, t_idx, :].squeeze(0)
    x_pt = pt_ah._project_actions(noisy_seq, emb_id)
    for blk in pt_ah.transformer_blocks:
        x_pt = blk(x_pt, ctx_pt, time_emb, None)
    x_pt = pt_ah.norm_out(x_pt)
    pt_out = pt_ah.mlp_head(pt_ah.seq_pool_proj(x_pt.reshape(B, -1)), emb_id)
    torch.nn.functional.mse_loss(pt_out, target).backward()

    def _up(arr):
        t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(arr, np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        t.set_requires_grad(False)
        return t

    pos_enc = pt_ah.action_encoder.pos_encoding(H_seq).float()
    cross_m = make_attention_mask_tensor(np.ones((B, H_seq, T_ctx + 1), dtype=bool))
    tt_out = tt_m(
        _up(noisy_seq.numpy()[:, None]),
        _up(pos_enc.numpy()[:, None]),
        _up(fused.numpy()[:, None]),
        _up(time_emb.numpy()[:, None, None]),
        cross_m,
        state=_up(state.numpy()[:, None, None]),
    )
    fwd_pcc = _pcc(tt_out.to_numpy(ttnn.DataType.FLOAT32)[:, 0, 0], pt_out.detach().numpy())
    assert fwd_pcc >= 0.995, f"evo1 fwd PCC={fwd_pcc}"

    lm = _up(np.ones((B, 1, 1, H_seq * D_a), np.float32))
    masked_mse_loss(tt_out, _up(target.numpy()[:, None, None]), lm, valid_count=float(B * H_seq * D_a)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    g_tt = ttnn.to_torch(tt_m.blocks[0].ff1.weight.tensor.get_grad()).float().reshape_as(pt_ah.transformer_blocks[0].ff[0].weight.grad).numpy()
    g_pt = pt_ah.transformer_blocks[0].ff[0].weight.grad.numpy()
    bwd_pcc = _pcc(g_tt, g_pt)
    assert bwd_pcc >= 0.99, f"evo1 bwd PCC={bwd_pcc}"

    lora_m = inject_lora_to_model(tt_m, "evo1", rank=4, alpha=8.0, target_modules=[r"blocks\.\d+\.(q_proj|v_proj)$"], trainable_modules=["mlp_fc2"])
    opt = ttml.optimizers.AdamW(
        tt_m.trainable_parameters(),
        ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True),
    )
    opt.zero_grad()
    masked_mse_loss(
        lora_m(_up(noisy_seq.numpy()[:, None]), _up(pos_enc.numpy()[:, None]), _up(fused.numpy()[:, None]), _up(time_emb.numpy()[:, None, None]), cross_m, state=_up(state.numpy()[:, None, None])),
        _up(target.numpy()[:, None, None]),
        lm,
        valid_count=float(B * H_seq * D_a),
    ).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    opt.step()
    old_w = pt_ah.transformer_blocks[0].attn.in_proj_weight.detach().clone()
    tt_m.export_to_evo1_policy(fake_policy)
    assert not torch.allclose(old_w, pt_ah.transformer_blocks[0].attn.in_proj_weight, atol=1e-6)


@pytest.mark.tt
def test_molmoact2_ttml_parity_lora_export(bh_device):
    import ttml
    import ttnn
    from lerobot.policies.molmoact2.molmoact2_hf_model.configuration_molmoact2 import MolmoAct2ActionExpertConfig
    from lerobot.policies.molmoact2.molmoact2_hf_model.modeling_molmoact2 import ActionExpert
    from tt_lerobot.models.model_utils import inject_lora_to_model
    from tt_lerobot.models.molmoact2_ttml import MolmoAct2ActionExpertTTML, MolmoAct2TTMLConfig
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.losses import masked_mse_loss

    torch.manual_seed(13)
    B, S_a, S_k, H, D_kv, D_a = 2, 8, 12, 128, 64, 7
    acfg = MolmoAct2ActionExpertConfig(
        hidden_size=H,
        num_layers=2,
        num_heads=4,
        mlp_ratio=2.0,
        ffn_multiple_of=32,
        max_action_dim=D_a,
        timestep_embed_dim=64,
        qk_norm=True,
        rope=True,
        context_layer_norm=True,
        dropout=0.0,
        attn_dropout=0.0,
    )
    pt_ae = ActionExpert(acfg, llm_dim=H, llm_kv_dim=D_kv, llm_num_layers=2).float().eval()
    fake_policy = types.SimpleNamespace(
        model=types.SimpleNamespace(action_expert=pt_ae),
        config=types.SimpleNamespace(chunk_size=S_a),
    )
    tt_m = MolmoAct2ActionExpertTTML(MolmoAct2TTMLConfig.from_molmoact2_policy(fake_policy))
    tt_m.load_from_molmoact2_policy(fake_policy)
    tt_m.train()

    noisy_a = torch.randn(B, S_a, D_a)
    t_val = torch.tensor([0.25, 0.75], dtype=torch.float32)
    enc_kv = [(torch.randn(B, S_k, D_kv), torch.randn(B, S_k, D_kv)) for _ in range(2)]
    target = torch.randn(B, S_a, D_a)

    # PyTorch reference
    ctx = pt_ae.prepare_context(encoder_kv_states=enc_kv, batch_size=B, seq_len=S_a, device=noisy_a.device, dtype=torch.float32)
    pt_out = pt_ae.forward_with_context(noisy_a, t_val, context=ctx)
    torch.nn.functional.mse_loss(pt_out, target).backward()

    def _up(arr):
        t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(arr, np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        t.set_requires_grad(False)
        return t

    t_sin = pt_ae.time_embed[0](t_val).float()
    cos_t, sin_t = pt_ae.blocks[0].self_attn.rope.build_cache(seq_len=S_a, device=noisy_a.device, dtype=torch.float32)
    enc_kv_tt = [(_up(k.numpy()[:, None]), _up(v.numpy()[:, None])) for k, v in enc_kv]
    self_m = make_attention_mask_tensor(np.ones((B, S_a, S_a), dtype=bool))
    cross_m = make_attention_mask_tensor(np.ones((B, S_a, S_k), dtype=bool))

    tt_out = tt_m(
        _up(noisy_a.numpy()[:, None]),
        _up(t_sin.numpy()[:, None, None]),
        enc_kv_tt,
        self_m,
        cross_m,
        _up(cos_t.expand(B, -1, -1, -1).numpy()),
        _up(sin_t.expand(B, -1, -1, -1).numpy()),
    )
    fwd_pcc = _pcc(tt_out.to_numpy(ttnn.DataType.FLOAT32)[:, 0], pt_out.detach().numpy())
    assert fwd_pcc >= 0.995, f"molmoact2 fwd PCC={fwd_pcc}"

    lm = _up(np.ones((B, 1, S_a, D_a), np.float32))
    masked_mse_loss(tt_out, _up(target.numpy()[:, None]), lm, valid_count=float(B * S_a * D_a)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    g_tt = ttnn.to_torch(tt_m.blocks[0].sa_qkv.weight.tensor.get_grad()).float().reshape_as(pt_ae.blocks[0].self_attn.qkv.weight.grad).numpy()
    g_pt = pt_ae.blocks[0].self_attn.qkv.weight.grad.numpy()
    bwd_pcc = _pcc(g_tt, g_pt)
    assert bwd_pcc >= 0.99, f"molmoact2 bwd PCC={bwd_pcc}"

    lora_m = inject_lora_to_model(tt_m, "molmoact2", rank=4, alpha=8.0, target_modules=[r"blocks\.\d+\.(sa_qkv|ca_q)$"], trainable_modules=["final_linear"])
    opt = ttml.optimizers.AdamW(
        tt_m.trainable_parameters(),
        ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True),
    )
    opt.zero_grad()
    masked_mse_loss(
        lora_m(_up(noisy_a.numpy()[:, None]), _up(t_sin.numpy()[:, None, None]), enc_kv_tt, self_m, cross_m, _up(cos_t.expand(B, -1, -1, -1).numpy()), _up(sin_t.expand(B, -1, -1, -1).numpy())),
        _up(target.numpy()[:, None]),
        lm,
        valid_count=float(B * S_a * D_a),
    ).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    opt.step()
    old_w = pt_ae.blocks[0].self_attn.qkv.weight.detach().clone()
    tt_m.export_to_molmoact2_policy(fake_policy)
    assert not torch.allclose(old_w, pt_ae.blocks[0].self_attn.qkv.weight, atol=1e-6)


@pytest.mark.tt
def test_eo1_ttml_parity_lora_export(bh_device):
    import ttml
    import ttnn
    from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding
    from lerobot.policies.eo1.modeling_eo1 import EO1VisionActionProjector
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLTextConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLTextModel
    from tt_lerobot.models.eo1_ttml import EO1BackboneTTML, EO1TTMLConfig
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.losses import masked_mse_loss
    from tt_lerobot.ops.rope import build_hf_rope_cos_sin

    torch.manual_seed(14)
    B, S_p, S_a, H, D_a = 2, 10, 8, 128, 8
    qcfg = Qwen2_5_VLTextConfig(
        vocab_size=64,
        hidden_size=H,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_scaling={"type": "default", "mrope_section": [4, 6, 6]},
    )
    qcfg._attn_implementation = "eager"
    pt_lm = Qwen2_5_VLTextModel(qcfg).float().eval()
    act_in = torch.nn.Linear(D_a, H).float()
    t_in = torch.nn.Linear(2 * H, H).float()
    t_out = torch.nn.Linear(H, H).float()
    act_out = EO1VisionActionProjector(H, D_a, num_layers=2, activation_layer="silu").float()

    fake_policy = types.SimpleNamespace(
        model=types.SimpleNamespace(
            vlm_backbone=types.SimpleNamespace(model=types.SimpleNamespace(language_model=pt_lm), lm_head=None),
            action_in_proj=act_in,
            action_time_mlp_in=t_in,
            action_time_mlp_out=t_out,
            action_out_proj=act_out,
            config=types.SimpleNamespace(action_act="silu"),
        )
    )
    tt_m = EO1BackboneTTML(EO1TTMLConfig.from_eo1_policy(fake_policy, include_lm_head=False))
    tt_m.load_from_eo1_policy(fake_policy)
    tt_m.train()

    pref = torch.randn(B, S_p, H)
    noisy_a = torch.randn(B, S_a, D_a)
    t_val = torch.tensor([0.3, 0.7], dtype=torch.float32)
    target = torch.randn(B, S_a, D_a)

    t_emb = create_sinusoidal_pos_embedding(t_val, H, min_period=4e-3, max_period=4.0, device=torch.device("cpu")).float()
    t_exp = t_emb[:, None, :].expand(B, S_a, H)
    act_t = t_out(torch.nn.functional.silu(t_in(torch.cat([act_in(noisy_a), t_exp], dim=-1))))
    full_e = torch.cat([pref, act_t], dim=1)
    pos_1d = torch.arange(S_p + S_a, dtype=torch.long)[None, :].expand(B, -1)
    pos_3d = pos_1d[None, :, :].expand(3, -1, -1)
    pt_h = pt_lm(inputs_embeds=full_e, position_ids=pos_3d).last_hidden_state
    pt_out = act_out(pt_h[:, S_p:])
    torch.nn.functional.mse_loss(pt_out, target).backward()

    def _up(arr):
        t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(arr, np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        t.set_requires_grad(False)
        return t

    S_tot = S_p + S_a
    causal = np.broadcast_to(np.tril(np.ones((S_tot, S_tot), dtype=bool))[None], (B, S_tot, S_tot)).copy()
    cos_t, sin_t = pt_lm.rotary_emb(full_e.detach(), pos_3d)
    cos = _up(cos_t.detach().numpy()[:, None, :, :])
    sin = _up(sin_t.detach().numpy()[:, None, :, :])
    mask_tt = make_attention_mask_tensor(causal)

    tt_out, _ = tt_m(_up(pref.numpy()[:, None]), _up(noisy_a.numpy()[:, None]), _up(t_exp.numpy()[:, None]), mask_tt, cos, sin)
    fwd_pcc = _pcc(tt_out.to_numpy(ttnn.DataType.FLOAT32)[:, 0], pt_out.detach().numpy())
    assert fwd_pcc >= 0.995, f"eo1 fwd PCC={fwd_pcc}"

    lm = _up(np.ones((B, 1, S_a, D_a), np.float32))
    masked_mse_loss(tt_out, _up(target.numpy()[:, None]), lm, valid_count=float(B * S_a * D_a)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    g_tt = ttnn.to_torch(tt_m.layers[0].q_proj.weight.tensor.get_grad()).float().reshape_as(pt_lm.layers[0].self_attn.q_proj.weight.grad).numpy()
    g_pt = pt_lm.layers[0].self_attn.q_proj.weight.grad.numpy()
    bwd_pcc = _pcc(g_tt, g_pt)
    assert bwd_pcc >= 0.99, f"eo1 bwd PCC={bwd_pcc}"

    lora_m = tt_m.inject_vlm_lora(rank=4, alpha=8.0)
    opt = ttml.optimizers.AdamW(
        tt_m.trainable_parameters(),
        ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True),
    )
    opt.zero_grad()
    o2, _ = lora_m(_up(pref.numpy()[:, None]), _up(noisy_a.numpy()[:, None]), _up(t_exp.numpy()[:, None]), mask_tt, cos, sin)
    masked_mse_loss(o2, _up(target.numpy()[:, None]), lm, valid_count=float(B * S_a * D_a)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    opt.step()
    old_w = pt_lm.layers[0].self_attn.q_proj.weight.detach().clone()
    tt_m.export_to_eo1_policy(fake_policy)
    assert not torch.allclose(old_w, pt_lm.layers[0].self_attn.q_proj.weight, atol=1e-6)
