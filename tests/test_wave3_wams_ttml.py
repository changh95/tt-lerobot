"""Wave 3 Blackhole TTML Parity, LoRA & Export Tests for all 6 WAMs:
  1. lawam (ConditionalFlowMatchingHead + AlternateVLDiT)
  2. cosmos3_nano (Qwen3VLMoTTextModel — 2-pathway SwiGLU MoT + QK-norm)
  3. cosmos3_edge (Nemotron3DenseVLMoTTextModel — 2-pathway ReLU² MoT + k_norm_und_for_gen)
  4. fastwam (Wan2.2 ActionDiT + MoT joint Video/Action blocks)
  5. longwam (LongWAMDiT — WanTransformer3DModel + ActionExpert _mixed_block)
  6. lingbot_va (WanTransformer3DModel dual-stream video + action DiT)
"""

from __future__ import annotations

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
def test_lawam_flow_head_parity_lora_export(bh_device):
    import ttml
    import ttnn
    from lerobot.policies.lawam.vlas.flowmatching_expert import (
        ConditionalFlowMatchingConfig,
        ConditionalFlowMatchingHead,
        build_time_grid,
    )
    from tt_lerobot.models.lawam_ttml import LaWAMFlowHeadTTML, LaWAMTTMLConfig
    from tt_lerobot.models.model_utils import inject_lora_to_model
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.losses import masked_mse_loss

    torch.manual_seed(30)
    B, T, S_vis, S_vlm = 2, 8, 8, 6
    H, V_dim, VLM_dim, A_dim, S_dim = 128, 128, 96, 8, 8
    fcfg = ConditionalFlowMatchingConfig(
        action_dim=A_dim,
        hidden_dim=H,
        num_layers=4,
        attention_heads=4,
        vlm_dim=VLM_dim,
        vision_dim=V_dim,
        num_vision_tokens=S_vis // 2,
        num_target_vision_tokens=2,
        use_state=True,
        state_dim=S_dim,
        num_embodiments=4,
        interleave_self_attention=True,
        use_alternate_vldit=True,
        attend_text_every_n_blocks=2,
        use_action_positional_embeddings=True,
    )
    pt_head = ConditionalFlowMatchingHead(fcfg).float().eval()
    for m in pt_head.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0

    tt_cfg = LaWAMTTMLConfig.from_flow_head(pt_head, embodiment_id=1)
    tt_m = LaWAMFlowHeadTTML(tt_cfg)
    tt_m.load_from_flow_head(pt_head)
    tt_m.train()

    h_t = torch.randn(B, S_vis // 2, V_dim)
    h_t1 = torch.randn(B, S_vis // 2, V_dim)
    h_vlm = torch.randn(B, S_vlm, VLM_dim)
    state = torch.randn(B, 1, S_dim)
    x_t = torch.randn(B, T, A_dim)
    target = torch.randn(B, T, A_dim)
    t_disc = torch.tensor([123, 456], dtype=torch.long)
    emb_id = torch.tensor([1, 1], dtype=torch.long)
    action_hz = torch.tensor([30.0, 30.0])

    # Run PyTorch exact reference through DiT + action_decoder
    cond_vlm = pt_head.enc_vlm(h_vlm)
    enc_hid = torch.cat([h_t, h_t1, cond_vlm], dim=1)
    cond_state = pt_head.enc_state(state, emb_id)
    fut = pt_head.future_tokens.weight.unsqueeze(0).expand(B, -1, -1)
    act_emb = pt_head.action_encoder(x_t, emb_id)
    hid = torch.cat([cond_state, fut, act_emb], dim=1)
    t_grid = build_time_grid(hz=action_hz, seq_len=T)
    pos_emb = torch.cat([torch.zeros(B, 1 + 2, H), pt_head.time_encoder(t_grid)], dim=1)
    S_enc = S_vis + S_vlm
    S_hid = 1 + 2 + T
    img_mask = torch.cat([torch.ones(B, S_vis, dtype=torch.bool), torch.zeros(B, S_vlm, dtype=torch.bool)], dim=1)
    vlm_mask = torch.cat([torch.zeros(B, S_vis, dtype=torch.bool), torch.ones(B, S_vlm, dtype=torch.bool)], dim=1)
    pt_dit_out = pt_head.DiT(
        hidden_states=hid,
        encoder_hidden_states=enc_hid,
        timestep=t_disc,
        hidden_attention_mask=torch.ones(B, S_hid, dtype=torch.bool),
        image_mask=img_mask,
        vlm_mask=vlm_mask,
        encoder_attention_mask=torch.ones(B, S_enc, dtype=torch.bool),
        hidden_positional_embeddings=pos_emb,
    )
    pt_vel = pt_head.action_decoder(pt_dit_out, emb_id)[:, -T:, :]
    torch.nn.functional.mse_loss(pt_vel, target).backward()

    # Run Blackhole TTML
    def _tt(arr):
        t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(arr, np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        t.set_requires_grad(False)
        return t

    dit_t_proj = pt_head.DiT.timestep_encoder.time_proj(t_disc).float().numpy()
    h_vis_np = torch.cat([h_t, h_t1], dim=1).numpy()
    c_img = np.broadcast_to(img_mask.numpy()[:, None, :], (B, S_hid, S_enc)).copy()
    c_txt = np.broadcast_to(vlm_mask.numpy()[:, None, :], (B, S_hid, S_enc)).copy()
    s_m = np.ones((B, S_hid, S_hid), dtype=bool)

    tt_vel = tt_m(
        _tt(h_vis_np[:, None]),
        _tt(h_vlm.numpy()[:, None]),
        _tt(x_t.numpy()[:, None]),
        _tt(dit_t_proj[:, None, None]),
        make_attention_mask_tensor(c_img),
        make_attention_mask_tensor(c_txt),
        make_attention_mask_tensor(s_m),
        state=_tt(state.numpy()[:, None]),
        hidden_pos_emb=_tt(pos_emb.numpy()[:, None]),
    )
    fwd_pcc = _pcc(tt_vel.to_numpy(ttnn.DataType.FLOAT32)[:, 0], pt_vel.detach().numpy())
    assert fwd_pcc >= 0.995, f"LaWAM fwd PCC={fwd_pcc}"

    lmask = _tt(np.ones((B, 1, T, A_dim), np.float32))
    masked_mse_loss(tt_vel, _tt(target.numpy()[:, None]), lmask, valid_count=float(B * T * A_dim)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    g_tt = ttnn.to_torch(tt_m.blocks[0].to_q.weight.tensor.get_grad()).float().reshape_as(pt_head.DiT.transformer_blocks[0].attn1.to_q.weight.grad).numpy()
    g_pt = pt_head.DiT.transformer_blocks[0].attn1.to_q.weight.grad.numpy()
    bwd_pcc = _pcc(g_tt, g_pt)
    assert bwd_pcc >= 0.99, f"LaWAM bwd PCC={bwd_pcc}"

    # LoRA + step + lossless export
    lora_m = inject_lora_to_model(
        tt_m, "lawam", rank=4, alpha=8.0,
        target_modules=[r"blocks\.\d+\.(to_q|to_k|to_v|to_out)$"],
        trainable_modules=["act_dec_1", "act_dec_2"],
    )
    opt = ttml.optimizers.AdamW(tt_m.trainable_parameters(), ttml.optimizers.AdamWConfig.make(1e-3, 0.9, 0.999, 1e-8, 0.0))
    opt.zero_grad()
    v2 = lora_m(
        _tt(h_vis_np[:, None]), _tt(h_vlm.numpy()[:, None]), _tt(x_t.numpy()[:, None]),
        _tt(dit_t_proj[:, None, None]), make_attention_mask_tensor(c_img), make_attention_mask_tensor(c_txt),
        make_attention_mask_tensor(s_m), state=_tt(state.numpy()[:, None]), hidden_pos_emb=_tt(pos_emb.numpy()[:, None]),
    )
    l2 = masked_mse_loss(v2, _tt(target.numpy()[:, None]), lmask, valid_count=float(B * T * A_dim))
    l2.backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    opt.step()

    w_before = pt_head.DiT.transformer_blocks[0].attn1.to_q.weight.detach().clone()
    tt_m.export_to_flow_head(pt_head)
    assert not torch.allclose(w_before, pt_head.DiT.transformer_blocks[0].attn1.to_q.weight)


@pytest.mark.tt
@pytest.mark.parametrize("variant", ["cosmos3_nano", "cosmos3_edge"])
def test_cosmos3_mot_parity_lora_export(bh_device, variant):
    import ttml
    import ttnn
    from lerobot.policies.cosmos3.configuration_cosmos3 import (
        Nemotron3DenseVLMoTTextConfig,
        Qwen3VLMoTTextConfig,
    )
    from lerobot.policies.cosmos3.modeling_cosmos3 import (
        Nemotron3DenseVLMoTTextModel,
        Qwen3VLMoTTextModel,
    )
    from tt_lerobot.models.cosmos3_ttml import Cosmos3MoTTTML, Cosmos3TTMLConfig
    from tt_lerobot.models.model_utils import inject_lora_to_model
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.losses import masked_mse_loss

    torch.manual_seed(31 if variant == "cosmos3_nano" else 32)
    B, S_u, S_g, H, hd = 2, 8, 8, 128, 64
    if variant == "cosmos3_nano":
        tcfg = Qwen3VLMoTTextConfig(
            vocab_size=64,
            hidden_size=H,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=hd,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [12, 10, 10], "mrope_interleaved": True},
        )
        tcfg._attn_implementation = "eager"
        pt_tm = Qwen3VLMoTTextModel(tcfg).float().eval()
    else:
        tcfg = Nemotron3DenseVLMoTTextConfig(
            vocab_size=64,
            hidden_size=H,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=hd,
            hidden_act="relu2",
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [12, 10, 10]},
        )
        tcfg._attn_implementation = "eager"
        pt_tm = Nemotron3DenseVLMoTTextModel(tcfg).float().eval()

    tt_cfg = Cosmos3TTMLConfig.from_mot_text_model(pt_tm, include_vfm_heads=False, train_gen_stream_only=False)
    tt_m = Cosmos3MoTTTML(tt_cfg)
    tt_m.load_from_mot_text_model(pt_tm)
    tt_m.train()

    emb_u = torch.randn(B, S_u, H)
    emb_g = torch.randn(B, S_g, H)
    pos_ids = torch.arange(S_u + S_g, dtype=torch.float32).view(1, 1, -1).expand(3, B, -1).contiguous()
    tgt_g = torch.randn(B, S_g, H)

    pt_out = pt_tm(inputs_embeds=emb_u, inputs_embeds_gen=emb_g, position_ids=pos_ids)
    torch.nn.functional.mse_loss(pt_out.last_hidden_state_gen, tgt_g).backward()

    with torch.no_grad():
        cos_all, sin_all = pt_tm.rotary_emb(emb_g, pos_ids)
    half = hd // 2
    cos_u = cos_all[:, :S_u, :half].numpy()
    sin_u = sin_all[:, :S_u, :half].numpy()
    cos_g = cos_all[:, S_u:, :half].numpy()
    sin_g = sin_all[:, S_u:, :half].numpy()

    def _tt(arr):
        t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(arr, np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        t.set_requires_grad(False)
        return t

    mask_u = np.broadcast_to(np.tril(np.ones((S_u, S_u), dtype=bool))[None], (B, S_u, S_u)).copy()
    mask_g = np.ones((B, S_g, S_u + S_g), dtype=bool)

    tt_u, tt_g = tt_m(
        _tt(emb_u.numpy()[:, None]),
        None, None, None, None,
        _tt(cos_u[:, None]), _tt(sin_u[:, None]), _tt(cos_g[:, None]), _tt(sin_g[:, None]),
        make_attention_mask_tensor(mask_u), make_attention_mask_tensor(mask_g),
        inputs_embeds_g=_tt(emb_g.numpy()[:, None]),
    )
    fwd_u = _pcc(tt_u.to_numpy(ttnn.DataType.FLOAT32)[:, 0], pt_out.last_hidden_state.detach().numpy())
    fwd_g = _pcc(tt_g.to_numpy(ttnn.DataType.FLOAT32)[:, 0], pt_out.last_hidden_state_gen.detach().numpy())
    assert fwd_u >= 0.995 and fwd_g >= 0.995, f"{variant} fwd PCC u={fwd_u}, g={fwd_g}"

    lmask = _tt(np.ones((B, 1, S_g, H), np.float32))
    masked_mse_loss(tt_g, _tt(tgt_g.numpy()[:, None]), lmask, valid_count=float(B * S_g * H)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    g_tt = ttnn.to_torch(tt_m.layers[0].q_proj_gen.weight.tensor.get_grad()).float().reshape_as(pt_tm.layers[0].self_attn.q_proj_gen.weight.grad).numpy()
    g_pt = pt_tm.layers[0].self_attn.q_proj_gen.weight.grad.numpy()
    bwd_pcc = _pcc(g_tt, g_pt)
    assert bwd_pcc >= 0.99, f"{variant} bwd PCC={bwd_pcc}"

    # LoRA on generation pathway + step + lossless export
    lora_m = inject_lora_to_model(
        tt_m, variant, rank=4, alpha=8.0,
        target_modules=[r"layers\.\d+\.(q_proj_gen|k_proj_gen|v_proj_gen|o_proj_gen)$"],
        trainable_modules=["norm_gen"],
    )
    opt = ttml.optimizers.AdamW(tt_m.trainable_parameters(), ttml.optimizers.AdamWConfig.make(1e-3, 0.9, 0.999, 1e-8, 0.0))
    opt.zero_grad()
    _, tg2 = lora_m(
        _tt(emb_u.numpy()[:, None]), None, None, None, None,
        _tt(cos_u[:, None]), _tt(sin_u[:, None]), _tt(cos_g[:, None]), _tt(sin_g[:, None]),
        make_attention_mask_tensor(mask_u), make_attention_mask_tensor(mask_g),
        inputs_embeds_g=_tt(emb_g.numpy()[:, None]),
    )
    masked_mse_loss(tg2, _tt(tgt_g.numpy()[:, None]), lmask, valid_count=float(B * S_g * H)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    opt.step()

    w_before = pt_tm.layers[0].self_attn.q_proj_gen.weight.detach().clone()
    tt_m.export_to_mot_text_model(pt_tm)
    assert not torch.allclose(w_before, pt_tm.layers[0].self_attn.q_proj_gen.weight)


@pytest.mark.tt
def test_fastwam_action_dit_parity_lora_export(bh_device):
    import ttml
    import ttnn
    from lerobot.policies.fastwam.wan.model import sinusoidal_embedding_1d
    from lerobot.policies.fastwam.wan.modular import ActionDiT
    from tt_lerobot.models.fastwam_ttml import FastWAMDiTTTML, FastWAMTTMLConfig
    from tt_lerobot.models.model_utils import inject_lora_to_model
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.losses import masked_mse_loss
    from tt_lerobot.ops.rope import complex_freqs_to_interleaved_cos_sin

    torch.manual_seed(33)
    B, T, S_ctx = 2, 8, 6
    H, FFN, A_dim, T_dim, F_dim = 128, 256, 8, 96, 64
    pt_adit = ActionDiT(
        hidden_dim=H,
        action_dim=A_dim,
        ffn_dim=FFN,
        text_dim=T_dim,
        freq_dim=F_dim,
        eps=1e-6,
        num_heads=2,
        attn_head_dim=64,
        num_layers=2,
        use_text_cross_attention=True,
    ).float().eval()

    tt_m = FastWAMDiTTTML(FastWAMTTMLConfig.from_action_dit(pt_adit))
    tt_m.load_from_action_dit(pt_adit)
    tt_m.train()

    actions = torch.randn(B, T, A_dim)
    ts = torch.tensor([250.0, 750.0])
    ctx = torch.randn(B, S_ctx, T_dim)
    target = torch.randn(B, T, A_dim)

    pt_out = pt_adit(actions, ts, ctx)
    torch.nn.functional.mse_loss(pt_out, target).backward()

    def _tt(arr):
        t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(arr, np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        t.set_requires_grad(False)
        return t

    t_sin = sinusoidal_embedding_1d(F_dim, ts).float().numpy()
    fr = pt_adit.freqs[:T].cpu().numpy()
    cos_t, sin_t = complex_freqs_to_interleaved_cos_sin(
        np.broadcast_to(fr.real[None], (B, T, fr.shape[-1])),
        np.broadcast_to(fr.imag[None], (B, T, fr.shape[-1])),
        repeat_pairs=True,
    )
    sa_m = make_attention_mask_tensor(np.ones((B, T, T), dtype=bool))
    ca_m = make_attention_mask_tensor(np.ones((B, T, S_ctx), dtype=bool))

    tt_out, _ = tt_m(
        _tt(actions.numpy()[:, None]), _tt(t_sin[:, None, None]), cos_t, sin_t, sa_m,
        context=_tt(ctx.numpy()[:, None]), act_context_mask=ca_m,
    )
    fwd_pcc = _pcc(tt_out.to_numpy(ttnn.DataType.FLOAT32)[:, 0], pt_out.detach().numpy())
    assert fwd_pcc >= 0.995, f"FastWAM ActionDiT fwd PCC={fwd_pcc}"

    lmask = _tt(np.ones((B, 1, T, A_dim), np.float32))
    masked_mse_loss(tt_out, _tt(target.numpy()[:, None]), lmask, valid_count=float(B * T * A_dim)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    g_tt = ttnn.to_torch(tt_m.action_blocks[0].sa_q.weight.tensor.get_grad()).float().reshape_as(pt_adit.blocks[0].self_attn.q.weight.grad).numpy()
    g_pt = pt_adit.blocks[0].self_attn.q.weight.grad.numpy()
    bwd_pcc = _pcc(g_tt, g_pt)
    assert bwd_pcc >= 0.99, f"FastWAM ActionDiT bwd PCC={bwd_pcc}"

    lora_m = inject_lora_to_model(
        tt_m, "fastwam", rank=4, alpha=8.0,
        target_modules=[r"action_blocks\.\d+\.(sa_q|sa_k|sa_v|sa_o)$"],
        trainable_modules=["action_encoder", "action_head"],
    )
    opt = ttml.optimizers.AdamW(tt_m.trainable_parameters(), ttml.optimizers.AdamWConfig.make(1e-3, 0.9, 0.999, 1e-8, 0.0))
    opt.zero_grad()
    o2, _ = lora_m(
        _tt(actions.numpy()[:, None]), _tt(t_sin[:, None, None]), cos_t, sin_t, sa_m,
        context=_tt(ctx.numpy()[:, None]), act_context_mask=ca_m,
    )
    masked_mse_loss(o2, _tt(target.numpy()[:, None]), lmask, valid_count=float(B * T * A_dim)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    opt.step()

    w_before = pt_adit.blocks[0].self_attn.q.weight.detach().clone()
    tt_m.export_to_action_dit(pt_adit)
    assert not torch.allclose(w_before, pt_adit.blocks[0].self_attn.q.weight)


@pytest.mark.tt
def test_longwam_mixed_dit_parity_lora_export(bh_device):
    import ttml
    import ttnn
    from lerobot.policies.longwam.configuration_longwam import LongWAMConfig
    from lerobot.policies.longwam.mot_longwam import LongWAMDiT
    from tt_lerobot.models.longwam_ttml import LongWAMDiTTTML, LongWAMTTMLConfig
    from tt_lerobot.models.model_utils import inject_lora_to_model
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.losses import masked_mse_loss
    from tt_lerobot.ops.rope import complex_freqs_to_interleaved_cos_sin

    torch.manual_seed(34)
    B, T_a, S_ctx = 2, 6, 5
    lcfg = LongWAMConfig(
        action_dim=8,
        action_horizon=T_a,
        n_action_steps=T_a,
        action_hidden_dim=128,
        action_ffn_dim=256,
        past_obs_steps=0,
        denoising="cod",
        imagine_sigma=0.0,
        video_config={
            "patch_size": [1, 2, 2],
            "num_attention_heads": 2,
            "attention_head_dim": 96,
            "in_channels": 4,
            "out_channels": 4,
            "text_dim": 96,
            "freq_dim": 64,
            "ffn_dim": 256,
            "num_layers": 2,
            "cross_attn_norm": True,
            "eps": 1e-6,
            "added_kv_proj_dim": None,
        },
    )
    pt_dit = LongWAMDiT(lcfg).float().eval()
    tt_m = LongWAMDiTTTML(LongWAMTTMLConfig.from_longwam_dit(pt_dit))
    tt_m.load_from_longwam_dit(pt_dit)
    tt_m.train()

    # Tiny video latent [B, C=4, F=2, H=4, W=4] -> grid=(2, 2, 2) -> S_v = 8 tokens
    latents = torch.randn(B, 4, 2, 4, 4)
    actions = torch.randn(B, T_a, 8)
    v_time = torch.tensor([300.0, 600.0])
    a_time = torch.tensor([400.0, 700.0])
    ctx = torch.randn(B, S_ctx, 96)
    tgt_a = torch.randn(B, T_a, 8)

    pt_vid, pt_act, _ = pt_dit(latents, actions, v_time, a_time, ctx)
    torch.nn.functional.mse_loss(pt_act, tgt_a).backward()

    # Prepare exact Blackhole inputs
    with torch.no_grad():
        vid_tok = pt_dit.video.patch_embedding(latents).flatten(2).transpose(1, 2).float()
        S_v = vid_tok.shape[1]
        frame_ids = torch.arange(2).repeat_interleave(4)
        v_times = v_time[:, None] * (frame_ids >= 1)
        v_t_sin = pt_dit.video.condition_embedder.timesteps_proj(v_times.flatten()).reshape(B, S_v, 64).float()
        a_t_sin = pt_dit.action.condition_embedder.timesteps_proj(a_time).float()
        vc_np, vs_np = (f.squeeze(0).squeeze(1).float().numpy() for f in pt_dit.video.rope(latents))
        ac_np = pt_dit.action.rope_cos[:T_a].float().numpy()
        as_np = pt_dit.action.rope_sin[:T_a].float().numpy()

    vid_cos, vid_sin = complex_freqs_to_interleaved_cos_sin(
        np.broadcast_to(vc_np[None], (B, S_v, vc_np.shape[-1])),
        np.broadcast_to(vs_np[None], (B, S_v, vs_np.shape[-1])),
        repeat_pairs=False,
    )
    act_cos, act_sin = complex_freqs_to_interleaved_cos_sin(
        np.broadcast_to(ac_np[None], (B, T_a, ac_np.shape[-1])),
        np.broadcast_to(as_np[None], (B, T_a, as_np.shape[-1])),
        repeat_pairs=False,
    )
    m = np.zeros((S_v + T_a, S_v + T_a), dtype=bool)
    fi = frame_ids.numpy()
    m[:S_v, :S_v] = fi[:, None] >= fi[None, :]
    m[S_v:, :] = True
    m[4:S_v, :] = True  # cod mode
    mixed_mask = make_attention_mask_tensor(np.broadcast_to(m[None], (B, S_v + T_a, S_v + T_a)).copy())
    v_ctx_m = make_attention_mask_tensor(np.ones((B, S_v, S_ctx), dtype=bool))
    a_ctx_m = make_attention_mask_tensor(np.ones((B, T_a, S_ctx), dtype=bool))

    def _tt(arr):
        t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(arr, np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        t.set_requires_grad(False)
        return t

    tt_v, tt_a = tt_m(
        _tt(vid_tok.numpy()[:, None]), _tt(actions.numpy()[:, None]),
        _tt(v_t_sin.numpy()[:, None]), _tt(a_t_sin.numpy()[:, None, None]),
        _tt(ctx.numpy()[:, None]), vid_cos, vid_sin, act_cos, act_sin,
        mixed_mask, v_ctx_m, a_ctx_m,
    )
    # Check both video and action forward parity!
    pt_vid_tok = (
        pt_vid.detach().reshape(B, 4, 2, 1, 2, 2, 2, 2).permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(B, S_v, -1).numpy()
    )
    fwd_v = _pcc(tt_v.to_numpy(ttnn.DataType.FLOAT32)[:, 0], pt_vid_tok)
    fwd_a = _pcc(tt_a.to_numpy(ttnn.DataType.FLOAT32)[:, 0], pt_act.detach().numpy())
    assert fwd_v >= 0.995 and fwd_a >= 0.995, f"LongWAM fwd PCC v={fwd_v}, a={fwd_a}"

    lmask = _tt(np.ones((B, 1, T_a, 8), np.float32))
    masked_mse_loss(tt_a, _tt(tgt_a.numpy()[:, None]), lmask, valid_count=float(B * T_a * 8)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    g_tt = ttnn.to_torch(tt_m.action_blocks[0].attn1_q.weight.tensor.get_grad()).float().reshape_as(pt_dit.action.blocks[0].attn1.to_q.weight.grad).numpy()
    g_pt = pt_dit.action.blocks[0].attn1.to_q.weight.grad.numpy()
    bwd_pcc = _pcc(g_tt, g_pt)
    assert bwd_pcc >= 0.99, f"LongWAM bwd PCC={bwd_pcc}"

    lora_m = inject_lora_to_model(
        tt_m, "longwam", rank=4, alpha=8.0,
        target_modules=[r"action_blocks\.\d+\.(attn1_q|attn1_k|attn1_v|attn1_o)$"],
        trainable_modules=["action_encoder", "action_head"],
    )
    opt = ttml.optimizers.AdamW(tt_m.trainable_parameters(), ttml.optimizers.AdamWConfig.make(1e-3, 0.9, 0.999, 1e-8, 0.0))
    opt.zero_grad()
    _, ta2 = lora_m(
        _tt(vid_tok.numpy()[:, None]), _tt(actions.numpy()[:, None]),
        _tt(v_t_sin.numpy()[:, None]), _tt(a_t_sin.numpy()[:, None, None]),
        _tt(ctx.numpy()[:, None]), vid_cos, vid_sin, act_cos, act_sin,
        mixed_mask, v_ctx_m, a_ctx_m,
    )
    masked_mse_loss(ta2, _tt(tgt_a.numpy()[:, None]), lmask, valid_count=float(B * T_a * 8)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    opt.step()

    w_before = pt_dit.action.blocks[0].attn1.to_q.weight.detach().clone()
    tt_m.export_to_longwam_dit(pt_dit)
    assert not torch.allclose(w_before, pt_dit.action.blocks[0].attn1.to_q.weight)


@pytest.mark.tt
def test_lingbot_va_wan_dit_parity_lora_export(bh_device):
    import ttml
    import ttnn
    from einops import rearrange
    from lerobot.policies.lingbot_va.utils import WanTransformer3DModel, get_mesh_id
    from tt_lerobot.models.lingbot_va_ttml import LingBotVADiTTTML, LingBotVATTMLConfig
    from tt_lerobot.models.model_utils import inject_lora_to_model
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.losses import masked_mse_loss
    from tt_lerobot.ops.rope import complex_freqs_to_interleaved_cos_sin

    torch.manual_seed(35)
    B, F_a, S_txt = 2, 6, 5
    pt_tr = WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=2,
        attention_head_dim=96,
        in_channels=4,
        out_channels=4,
        action_dim=8,
        text_dim=96,
        freq_dim=64,
        ffn_dim=256,
        num_layers=2,
        cross_attn_norm=True,
        eps=1e-6,
        attn_mode="torch",
    ).float().eval()

    tt_m = LingBotVADiTTTML(LingBotVATTMLConfig.from_wan_transformer(pt_tr))
    tt_m.load_from_wan_transformer(pt_tr)
    tt_m.train()

    # Action stream exact parity against pt_tr(action_mode=True)
    act_5d = torch.randn(B, 8, F_a, 1, 1)
    ts = torch.tensor([[200.0] * F_a, [600.0] * F_a])
    txt = torch.randn(B, S_txt, 96)
    grid = get_mesh_id(F_a, 1, 1, t=1, action=True)[None].repeat(B, 1, 1)
    tgt_a = torch.randn(B, F_a, 8)

    pt_out = pt_tr(
        {"noisy_latents": act_5d, "timesteps": ts, "text_emb": txt, "grid_id": grid},
        action_mode=True,
        train_mode=False,
    )
    torch.nn.functional.mse_loss(pt_out, tgt_a).backward()

    with torch.no_grad():
        act_tok = rearrange(act_5d, "b c f h w -> b (f h w) c").float()
        act_t_sin = pt_tr.condition_embedder_action.timesteps_proj(ts.reshape(-1)).reshape(B, F_a, 64).float()
        freqs = pt_tr.rope(grid).cpu().numpy()

    cos_t, sin_t = complex_freqs_to_interleaved_cos_sin(freqs.real, freqs.imag, repeat_pairs=True)
    sa_m = make_attention_mask_tensor(np.ones((B, F_a, F_a), dtype=bool))
    ca_m = make_attention_mask_tensor(np.ones((B, F_a, S_txt), dtype=bool))

    def _tt(arr):
        t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(arr, np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        t.set_requires_grad(False)
        return t

    _, tt_a = tt_m(
        _tt(txt.numpy()[:, None]), cos_t, sin_t, sa_m, ca_m,
        action_tokens=_tt(act_tok.numpy()[:, None]),
        action_time_sin=_tt(act_t_sin.numpy()[:, None]),
    )
    fwd_pcc = _pcc(tt_a.to_numpy(ttnn.DataType.FLOAT32)[:, 0], pt_out.detach().numpy())
    assert fwd_pcc >= 0.995, f"LingBot-VA fwd PCC={fwd_pcc}"

    lmask = _tt(np.ones((B, 1, F_a, 8), np.float32))
    masked_mse_loss(tt_a, _tt(tgt_a.numpy()[:, None]), lmask, valid_count=float(B * F_a * 8)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    g_tt = ttnn.to_torch(tt_m.blocks[0].attn1_q.weight.tensor.get_grad()).float().reshape_as(pt_tr.blocks[0].attn1.to_q.weight.grad).numpy()
    g_pt = pt_tr.blocks[0].attn1.to_q.weight.grad.numpy()
    bwd_pcc = _pcc(g_tt, g_pt)
    assert bwd_pcc >= 0.99, f"LingBot-VA bwd PCC={bwd_pcc}"

    lora_m = inject_lora_to_model(
        tt_m, "lingbot_va", rank=4, alpha=8.0,
        target_modules=[r"blocks\.\d+\.(attn1_q|attn1_k|attn1_v|attn1_o)$"],
        trainable_modules=["action_embedder", "action_proj_out"],
    )
    opt = ttml.optimizers.AdamW(tt_m.trainable_parameters(), ttml.optimizers.AdamWConfig.make(1e-3, 0.9, 0.999, 1e-8, 0.0))
    opt.zero_grad()
    _, ta2 = lora_m(
        _tt(txt.numpy()[:, None]), cos_t, sin_t, sa_m, ca_m,
        action_tokens=_tt(act_tok.numpy()[:, None]),
        action_time_sin=_tt(act_t_sin.numpy()[:, None]),
    )
    masked_mse_loss(ta2, _tt(tgt_a.numpy()[:, None]), lmask, valid_count=float(B * F_a * 8)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    opt.step()

    w_before = pt_tr.blocks[0].attn1.to_q.weight.detach().clone()
    tt_m.export_to_wan_transformer(pt_tr)
    assert not torch.allclose(w_before, pt_tr.blocks[0].attn1.to_q.weight)
