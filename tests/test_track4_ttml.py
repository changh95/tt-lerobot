"""Track 4 tests: fineart_vla + xvla/vla_jepa/g05/groot Blackhole ttml parity/LoRA/FSDP + gRPC HIL-SERL."""

from __future__ import annotations

import threading
import types
from pathlib import Path

import numpy as np
import pytest
import torch


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    x = a.astype(np.float64).reshape(-1)
    y = b.astype(np.float64).reshape(-1)
    if np.std(x) < 1e-12 and np.std(y) < 1e-12:
        return 1.0
    return float(np.corrcoef(x, y)[0, 1])


# =========================================================================
# CPU Unit Tests (no Blackhole hardware required)
# =========================================================================


def test_supported_tt_policies_27_and_lora_specs():
    from tt_lerobot.models.model_utils import _DEFAULT_LORA_SPECS
    from tt_lerobot.train.unified_train import SUPPORTED_TT_POLICIES

    expected = {
        "act",
        "diffusion",
        "vqbet",
        "multi_task_dit",
        "tdmpc",
        "smolvla",
        "pi0",
        "pi05",
        "pi0_fast",
        "fineart_vla",
        "xvla",
        "vla_jepa",
        "g05",
        "groot",
        "dm05",
        "evo1",
        "molmoact2",
        "eo1",
        "nat_vla",
        "wall_oss_05",
        "lingbot_vla_v2",
        "lawam",
        "cosmos3_nano",
        "cosmos3_edge",
        "fastwam",
        "longwam",
        "lingbot_va",
    }
    assert set(SUPPORTED_TT_POLICIES) == expected
    assert len(SUPPORTED_TT_POLICIES) == 27
    for name in (
        "xvla",
        "vla_jepa",
        "g05",
        "groot",
        "pi0_fast",
        "dm05",
        "evo1",
        "molmoact2",
        "eo1",
        "nat_vla",
        "wall_oss_05",
        "lingbot_vla_v2",
        "lawam",
        "cosmos3_nano",
        "cosmos3_edge",
        "fastwam",
        "longwam",
        "lingbot_va",
    ):
        assert name in _DEFAULT_LORA_SPECS


def test_hil_serl_replay_buffer_and_wire_serialization():
    from lerobot.transport.utils import bytes_to_transitions
    from lerobot.utils.constants import OBS_STATE
    from tt_lerobot.rl.hil_serl import HILSERLReplayBuffer, transitions_to_bytes

    buf = HILSERLReplayBuffer(obs_dim=8, action_dim=2, capacity=16)
    rng = np.random.default_rng(0)
    for i in range(10):
        buf.add(
            np.full(8, float(i), dtype=np.float32),
            np.array([0.1 * i, -0.1 * i], dtype=np.float32),
            float(i),
            np.full(8, float(i + 1), dtype=np.float32),
            i == 9,
            is_intervention=(i % 2 == 0),
        )
    assert len(buf) == 10
    o, a, r, no, d = buf.sample(4, rng)
    assert o.shape == (4, 8) and a.shape == (4, 2) and r.shape == (4,) and no.shape == (4, 8) and d.shape == (4,)

    tr = [
        {
            "state": {OBS_STATE: torch.ones(8)},
            "action": torch.zeros(2),
            "reward": 1.5,
            "next_state": {OBS_STATE: torch.ones(8) * 2.0},
            "done": False,
            "truncated": False,
            "complementary_info": {"is_intervention": True},
        }
    ]
    raw = transitions_to_bytes(tr)
    dec = bytes_to_transitions(raw)
    assert len(dec) == 1
    assert dec[0]["reward"] == 1.5
    assert dec[0]["complementary_info"]["is_intervention"] is True


# =========================================================================
# Live Blackhole Silicon Parity, LoRA, Export & gRPC HIL-SERL Tests
# =========================================================================


@pytest.fixture(scope="module")
def bh_device():
    import ttml

    ttml.open_device_mesh(ttml.Mesh((1, 1), ("tp", "dp")))
    try:
        yield
    finally:
        ttml.close_device_mesh()


@pytest.mark.tt
def test_xvla_ttml_parity_lora_and_export(bh_device):
    import ttml
    import ttnn
    from lerobot.policies.xvla.soft_transformer import SoftPromptedTransformer, timestep_embedding
    from tt_lerobot.models.model_utils import inject_lora_to_model
    from tt_lerobot.models.xvla_ttml import XVLASoftTransformerTTML, XVLATTMLConfig
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.losses import masked_mse_loss

    torch.manual_seed(0)
    B, T_act, T_vlm, T_aux = 2, 8, 12, 8
    D_a, D_p, D_t, H = 8, 8, 16, 128

    pt_tr = SoftPromptedTransformer(
        hidden_size=H,
        multi_modal_input_size=H,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        num_domains=4,
        dim_action=D_a,
        dim_propio=D_p,
        len_soft_prompts=4,
        dim_time=D_t,
        max_len_seq=64,
        use_hetero_proj=False,
    ).eval()
    # Disable dropout for exact deterministic parity check
    for m in pt_tr.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0

    fake_policy = types.SimpleNamespace(
        model=types.SimpleNamespace(transformer=pt_tr, dim_action=D_a, dim_proprio=D_p, chunk_size=T_act),
        config=types.SimpleNamespace(action_feature=types.SimpleNamespace(shape=(D_a,))),
    )
    cfg = XVLATTMLConfig.from_xvla_policy(fake_policy, domain_id=1)
    tt_m = XVLASoftTransformerTTML(cfg)
    tt_m.load_from_xvla_policy(fake_policy)
    tt_m.train()

    dom = torch.full((B,), 1, dtype=torch.long)
    vlm_f = torch.randn(B, T_vlm, H)
    aux_f = torch.randn(B, T_aux, H)
    act_n = torch.randn(B, T_act, D_a)
    prop = torch.randn(B, D_p)
    t_val = torch.tensor([0.25, 0.75], dtype=torch.float32)
    target = torch.randn(B, T_act, D_a)

    # PyTorch forward + backward
    pt_out = pt_tr(dom, vlm_f, aux_f, act_n, prop, t_val)
    pt_loss = torch.nn.functional.mse_loss(pt_out, target)
    pt_loss.backward()

    # Build Blackhole inputs
    time_emb = timestep_embedding(t_val, D_t)
    act_tok = torch.cat(
        [act_n, prop.unsqueeze(1).expand(B, T_act, D_p), time_emb.unsqueeze(1).expand(B, T_act, D_t)], dim=-1
    )
    total_seq = T_act + T_vlm + T_aux + 4
    full_mask = make_attention_mask_tensor(np.ones((B, total_seq, total_seq), dtype=bool))
    def _up(x):
        t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(x.numpy()[:, None, :, :], np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        t.set_requires_grad(False)
        return t

    tt_out = tt_m(_up(act_tok), _up(vlm_f), _up(aux_f), full_mask, num_actions=T_act)
    tt_out_np = tt_out.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :]
    fwd_pcc = _pcc(tt_out_np, pt_out.detach().numpy())
    assert fwd_pcc >= 0.995, f"X-VLA forward PCC too low: {fwd_pcc}"

    loss_mask = ttml.autograd.Tensor.from_numpy(np.ones((B, 1, T_act, D_a), np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    loss_mask.set_requires_grad(False)
    tt_loss = masked_mse_loss(tt_out, _up(target), loss_mask, valid_count=float(B * T_act * D_a))
    tt_loss.backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    g_tt = ttnn.to_torch(tt_m.blocks[0].fc1.weight.tensor.get_grad()).float().reshape_as(pt_tr.blocks[0].mlp.fc1.weight.grad).numpy()
    g_pt = pt_tr.blocks[0].mlp.fc1.weight.grad.numpy()
    bwd_pcc = _pcc(g_tt, g_pt)
    assert bwd_pcc >= 0.99, f"X-VLA backward grad PCC too low: {bwd_pcc}"

    # LoRA inject + 1 AdamW step + lossless merge export
    lora_m = inject_lora_to_model(tt_m, "xvla", rank=4, alpha=8.0)
    opt = ttml.optimizers.AdamW(
        tt_m.trainable_parameters(),
        ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True),
    )
    opt.zero_grad()
    out2 = lora_m(_up(act_tok), _up(vlm_f), _up(aux_f), full_mask, num_actions=T_act)
    l2 = masked_mse_loss(out2, _up(target), loss_mask, valid_count=float(B * T_act * D_a))
    l2.backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    opt.step()

    old_w = pt_tr.blocks[0].attn.qkv.weight.detach().clone()
    tt_m.export_to_xvla_policy(fake_policy)
    assert not torch.allclose(old_w, pt_tr.blocks[0].attn.qkv.weight, atol=1e-6)


@pytest.mark.tt
def test_vla_jepa_ttml_parity_lora_and_export(bh_device):
    import ttml
    import ttnn
    from lerobot.policies.vla_jepa.action_head import VLAJEPAActionHead
    from lerobot.policies.vla_jepa.configuration_vla_jepa import VLAJEPAConfig
    from tt_lerobot.models.model_utils import inject_lora_to_model
    from tt_lerobot.models.vla_jepa_ttml import VLAJEPADiTTTML, VLAJEPATTMLConfig
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.losses import masked_mse_loss

    torch.manual_seed(1)
    B, T_act, T_enc, D_a, D_s, D_enc = 2, 8, 12, 7, 8, 128
    cfg_pt = VLAJEPAConfig(
        action_dim=D_a,
        state_dim=D_s,
        chunk_size=T_act,
        n_action_steps=T_act,
        action_model_type="DiT-test",
        action_num_heads=4,
        action_attention_head_dim=32,
        action_hidden_size=128,
        action_num_layers=2,
        action_dropout=0.0,
        num_embodied_action_tokens_per_instruction=4,
        action_max_seq_len=64,
    )
    pt_ah = VLAJEPAActionHead(cfg_pt, cross_attention_dim=D_enc).eval()
    fake_policy = types.SimpleNamespace(
        model=types.SimpleNamespace(action_model=pt_ah),
        config=cfg_pt,
    )

    tt_m = VLAJEPADiTTTML(VLAJEPATTMLConfig.from_vla_jepa_policy(fake_policy))
    tt_m.load_from_vla_jepa_policy(fake_policy)
    tt_m.train()

    noisy_a = torch.randn(B, T_act, D_a)
    state = torch.randn(B, 1, D_s)
    cond = torch.randn(B, T_enc, D_enc)
    t_disc = torch.tensor([120, 640], dtype=torch.long)
    target = torch.randn(B, T_act, D_a)

    # PyTorch reference forward + backward
    hs_pt = pt_ah._build_inputs(noisy_a, state, t_disc)
    dit_out = pt_ah.model(hidden_states=hs_pt, encoder_hidden_states=cond, timestep=t_disc)
    pt_out = pt_ah.action_decoder(dit_out[:, -T_act:])
    pt_loss = torch.nn.functional.mse_loss(pt_out, target)
    pt_loss.backward()

    # Blackhole forward + backward
    act_time_sin = pt_ah.action_encoder.pos_encoding(t_disc.unsqueeze(1).expand(-1, T_act)).float()
    dit_time_proj = pt_ah.model.timestep_encoder.time_proj(t_disc).float()
    n_q = 1 + 4 + T_act
    cross_m = make_attention_mask_tensor(np.ones((B, n_q, T_enc), dtype=bool))
    self_m = make_attention_mask_tensor(np.ones((B, n_q, n_q), dtype=bool))

    def _up(x, nd4=False):
        arr = x.numpy()
        if not nd4:
            arr = arr[:, None, :, :]
        t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(arr, np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        t.set_requires_grad(False)
        return t

    tt_out = tt_m(
        _up(noisy_a),
        _up(act_time_sin),
        _up(dit_time_proj[:, None, None, :], nd4=True),
        _up(cond),
        cross_m,
        self_m,
        state=_up(state),
    )
    fwd_pcc = _pcc(tt_out.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :], pt_out.detach().numpy())
    assert fwd_pcc >= 0.995, f"VLA-JEPA forward PCC too low: {fwd_pcc}"

    lm = ttml.autograd.Tensor.from_numpy(np.ones((B, 1, T_act, D_a), np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    lm.set_requires_grad(False)
    tt_loss = masked_mse_loss(tt_out, _up(target), lm, valid_count=float(B * T_act * D_a))
    tt_loss.backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    g_tt = ttnn.to_torch(tt_m.blocks[0].to_q.weight.tensor.get_grad()).float().reshape_as(pt_ah.model.transformer_blocks[0].attn1.to_q.weight.grad).numpy()
    g_pt = pt_ah.model.transformer_blocks[0].attn1.to_q.weight.grad.numpy()
    bwd_pcc = _pcc(g_tt, g_pt)
    assert bwd_pcc >= 0.99, f"VLA-JEPA backward grad PCC too low: {bwd_pcc}"

    # LoRA inject + step + export
    lora_m = inject_lora_to_model(tt_m, "vla_jepa", rank=4, alpha=8.0)
    opt = ttml.optimizers.AdamW(
        tt_m.trainable_parameters(),
        ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True),
    )
    opt.zero_grad()
    out2 = lora_m(
        _up(noisy_a), _up(act_time_sin), _up(dit_time_proj[:, None, None, :], nd4=True),
        _up(cond), cross_m, self_m, state=_up(state),
    )
    masked_mse_loss(out2, _up(target), lm, valid_count=float(B * T_act * D_a)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    opt.step()
    old_w = pt_ah.model.transformer_blocks[0].attn1.to_q.weight.detach().clone()
    tt_m.export_to_vla_jepa_policy(fake_policy)
    assert not torch.allclose(old_w, pt_ah.model.transformer_blocks[0].attn1.to_q.weight, atol=1e-6)


@pytest.mark.tt
def test_g05_ttml_parity_lora_and_export(bh_device):
    import ttml
    import ttnn
    from lerobot.policies.g05.modeling_g05 import G05ActionExpert
    from transformers.cache_utils import DynamicCache
    from tt_lerobot.models.g05_ttml import G05ActionExpertTTML, G05TTMLConfig, g05_time_sinusoidal_embedding
    from tt_lerobot.models.model_utils import inject_lora_to_model
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.losses import masked_mse_loss

    torch.manual_seed(2)
    B, S_p, S_a, H, D_a = 2, 10, 8, 128, 14
    values = {
        "hidden_size": H,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 1024,
        "input_dim": D_a,
        "output_dim": D_a,
        "attention_bias": False,
        "hidden_act": "silu",
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
        "layer_types": ["full_attention", "full_attention"],
    }
    pt_ae = G05ActionExpert(values).eval()
    pt_ae.config._attn_implementation = "eager"
    with torch.no_grad():
        for m in pt_ae.modules():
            if hasattr(m, "dense") and isinstance(m.dense, torch.nn.Linear):
                m.dense.weight.normal_(0.0, 0.1)
                m.dense.bias.normal_(0.0, 0.1)
    fake_policy = types.SimpleNamespace(
        backend=types.SimpleNamespace(
            model=types.SimpleNamespace(action_expert=pt_ae),
            model_config={"fm": {"flow_sig_min": 0.001, "fm_weight": 1.0}},
        ),
        config=types.SimpleNamespace(chunk_size=S_a),
    )

    tt_m = G05ActionExpertTTML(G05TTMLConfig.from_g05_policy(fake_policy))
    tt_m.load_from_g05_policy(fake_policy)
    tt_m.train()

    noisy_a = torch.randn(B, S_a, D_a)
    timesteps = torch.tensor([0.3, 0.7], dtype=torch.float32)
    target = torch.randn(B, S_a, D_a)

    # Prefix KV cache (2 layers, [B, H_kv=2, S_p, HD=32])
    cache = DynamicCache()
    prefix_kv_pt = []
    for i in range(2):
        k_p = torch.randn(B, 2, S_p, 32)
        v_p = torch.randn(B, 2, S_p, 32)
        cache.update(k_p.clone(), v_p.clone(), i)
        prefix_kv_pt.append((k_p, v_p))

    pos_1d = torch.arange(S_p, S_p + S_a, dtype=torch.long)[None, :].expand(B, -1)
    pos_3d = pos_1d[None, :, :].expand(3, -1, -1)
    attn_mask_4d = torch.zeros(B, 1, S_a, S_p + S_a, dtype=torch.float32)

    # PyTorch reference forward + backward
    emb_pt = pt_ae.embed(noisy_a)
    tcond_pt = pt_ae.encode_time(timesteps)
    h_pt = pt_ae(emb_pt, attention_mask=attn_mask_4d, position_ids=pos_3d, cache=cache, time_cond=tcond_pt)
    pt_out = pt_ae.decode(h_pt)
    pt_loss = torch.nn.functional.mse_loss(pt_out, target)
    pt_loss.backward()

    # Blackhole forward + backward
    cos_t, sin_t = pt_ae.rotary_emb(emb_pt.detach(), pos_3d)
    time_sin_np = g05_time_sinusoidal_embedding(timesteps.numpy(), H)

    def _up(arr):
        t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(arr, np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        t.set_requires_grad(False)
        return t

    prefix_kv_tt = [(_up(k.numpy()), _up(v.numpy())) for k, v in prefix_kv_pt]
    masks_tt = [make_attention_mask_tensor(np.ones((B, S_a, S_p + S_a), dtype=bool)) for _ in range(2)]
    tt_out = tt_m(
        _up(noisy_a.numpy()[:, None, :, :]),
        _up(time_sin_np),
        prefix_kv_tt,
        masks_tt,
        _up(cos_t.detach().numpy()[:, None, :, :]),
        _up(sin_t.detach().numpy()[:, None, :, :]),
    )
    fwd_pcc = _pcc(tt_out.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :], pt_out.detach().numpy())
    assert fwd_pcc >= 0.995, f"G0.5 forward PCC too low: {fwd_pcc}"

    lm = _up(np.ones((B, 1, S_a, D_a), np.float32))
    tt_loss = masked_mse_loss(tt_out, _up(target.numpy()[:, None, :, :]), lm, valid_count=float(B * S_a * D_a))
    tt_loss.backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    g_tt = ttnn.to_torch(tt_m.layers[0].q_proj.weight.tensor.get_grad()).float().reshape_as(pt_ae.layers[0].self_attn.q_proj.weight.grad).numpy()
    g_pt = pt_ae.layers[0].self_attn.q_proj.weight.grad.numpy()
    bwd_pcc = _pcc(g_tt, g_pt)
    assert bwd_pcc >= 0.99, f"G0.5 backward grad PCC too low: {bwd_pcc}"

    # LoRA inject + step + export
    lora_m = inject_lora_to_model(tt_m, "g05", rank=4, alpha=8.0)
    opt = ttml.optimizers.AdamW(
        tt_m.trainable_parameters(),
        ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True),
    )
    opt.zero_grad()
    out2 = lora_m(
        _up(noisy_a.numpy()[:, None, :, :]), _up(time_sin_np), prefix_kv_tt, masks_tt,
        _up(cos_t.detach().numpy()[:, None, :, :]), _up(sin_t.detach().numpy()[:, None, :, :]),
    )
    masked_mse_loss(out2, _up(target.numpy()[:, None, :, :]), lm, valid_count=float(B * S_a * D_a)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    opt.step()
    old_w = pt_ae.layers[0].self_attn.q_proj.weight.detach().clone()
    tt_m.export_to_g05_policy(fake_policy)
    assert not torch.allclose(old_w, pt_ae.layers[0].self_attn.q_proj.weight, atol=1e-6)


@pytest.mark.tt
def test_groot_ttml_parity_lora_and_export(bh_device):
    import ttml
    import ttnn
    from lerobot.policies.groot.groot_n1_7 import GR00TN17ActionHead, GR00TN17Config
    from tt_lerobot.models.groot_ttml import GR00TN17ActionHeadTTML, GR00TTTMLConfig
    from tt_lerobot.models.model_utils import inject_lora_to_model
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.losses import masked_mse_loss

    torch.manual_seed(3)
    B, T_vl, T_act, D_vl, D_in, H, D_a, D_s = 2, 12, 8, 128, 128, 128, 8, 8
    g_cfg = GR00TN17Config(
        backbone_embedding_dim=D_vl,
        hidden_size=H,
        input_embedding_dim=D_in,
        max_state_dim=D_s,
        max_action_dim=D_a,
        action_horizon=T_act,
        state_history_length=1,
        add_pos_embed=True,
        use_vlln=True,
        max_seq_len=64,
        use_alternate_vl_dit=True,
        attend_text_every_n_blocks=2,
        state_dropout_prob=0.0,
        max_num_embodiments=4,
        diffusion_model_cfg={
            "positional_embeddings": None,
            "num_layers": 4,
            "num_attention_heads": 4,
            "attention_head_dim": 32,
            "norm_type": "ada_norm",
            "dropout": 0.0,
            "final_dropout": False,
            "output_dim": H,
            "interleave_self_attention": True,
            "activation_fn": "gelu-approximate",
        },
        vl_self_attention_cfg={
            "positional_embeddings": None,
            "num_layers": 1,
            "num_attention_heads": 4,
            "attention_head_dim": 32,
            "dropout": 0.0,
            "final_dropout": False,
            "activation_fn": "gelu-approximate",
        },
    )
    pt_ah = GR00TN17ActionHead(g_cfg).eval()
    fake_policy = types.SimpleNamespace(_groot_model=types.SimpleNamespace(action_head=pt_ah))

    tt_m = GR00TN17ActionHeadTTML(GR00TTTMLConfig.from_groot_policy(fake_policy, embodiment_id=1))
    tt_m.load_from_groot_policy(fake_policy)
    tt_m.train()

    vl_in = torch.randn(B, T_vl, D_vl)
    state = torch.randn(B, 1, D_s)
    noisy_a = torch.randn(B, T_act, D_a)
    t_disc = torch.tensor([200, 750], dtype=torch.long)
    emb_id = torch.full((B,), 1, dtype=torch.long)
    bb_mask = torch.ones(B, T_vl, dtype=torch.bool)
    img_mask = torch.zeros(B, T_vl, dtype=torch.bool)
    img_mask[:, :6] = True
    target = torch.randn(B, T_act, D_a)

    # PyTorch reference forward + backward
    vl_proc = pt_ah.vl_self_attention(pt_ah.vlln(vl_in))
    st_f = pt_ah.state_encoder(state, emb_id)
    act_f = pt_ah.action_encoder(noisy_a, t_disc, emb_id) + pt_ah.position_embedding(torch.arange(T_act))[None]
    sa = torch.cat([st_f, act_f], dim=1)
    dit_out, _ = pt_ah.model(
        hidden_states=sa,
        encoder_hidden_states=vl_proc,
        encoder_attention_mask=bb_mask,
        timestep=t_disc,
        return_all_hidden_states=True,
        image_mask=img_mask,
        backbone_attention_mask=bb_mask,
    )
    pt_out = pt_ah.action_decoder(dit_out, emb_id)[:, -T_act:]
    pt_loss = torch.nn.functional.mse_loss(pt_out, target)
    pt_loss.backward()

    # Blackhole forward + backward
    act_time_sin = pt_ah.action_encoder.pos_encoding(t_disc.unsqueeze(1).expand(-1, T_act)).float()
    dit_time_proj = pt_ah.model.timestep_encoder.time_proj(t_disc).float()
    n_q = 1 + T_act
    vl_sa_m = make_attention_mask_tensor(np.ones((B, T_vl, T_vl), dtype=bool))
    img_cm = make_attention_mask_tensor(np.broadcast_to((img_mask & bb_mask).numpy()[:, None, :], (B, n_q, T_vl)).copy())
    txt_cm = make_attention_mask_tensor(np.broadcast_to(((~img_mask) & bb_mask).numpy()[:, None, :], (B, n_q, T_vl)).copy())
    self_m = make_attention_mask_tensor(np.ones((B, n_q, n_q), dtype=bool))

    def _up(arr):
        t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(arr, np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        t.set_requires_grad(False)
        return t

    tt_out = tt_m(
        _up(vl_in.numpy()[:, None, :, :]),
        _up(state.numpy()[:, None, :, :]),
        _up(noisy_a.numpy()[:, None, :, :]),
        _up(act_time_sin.numpy()[:, None, :, :]),
        _up(dit_time_proj.numpy()[:, None, None, :]),
        vl_sa_m,
        img_cm,
        txt_cm,
        self_m,
    )
    fwd_pcc = _pcc(tt_out.to_numpy(ttnn.DataType.FLOAT32)[:, 0, :, :], pt_out.detach().numpy())
    assert fwd_pcc >= 0.995, f"GR00T forward PCC too low: {fwd_pcc}"

    lm = _up(np.ones((B, 1, T_act, D_a), np.float32))
    tt_loss = masked_mse_loss(tt_out, _up(target.numpy()[:, None, :, :]), lm, valid_count=float(B * T_act * D_a))
    tt_loss.backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    g_tt = ttnn.to_torch(tt_m.blocks[0].to_q.weight.tensor.get_grad()).float().reshape_as(pt_ah.model.transformer_blocks[0].attn1.to_q.weight.grad).numpy()
    g_pt = pt_ah.model.transformer_blocks[0].attn1.to_q.weight.grad.numpy()
    bwd_pcc = _pcc(g_tt, g_pt)
    assert bwd_pcc >= 0.99, f"GR00T backward grad PCC too low: {bwd_pcc}"

    # LoRA inject + step + export
    lora_m = inject_lora_to_model(tt_m, "groot", rank=4, alpha=8.0)
    opt = ttml.optimizers.AdamW(
        tt_m.trainable_parameters(),
        ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True),
    )
    opt.zero_grad()
    out2 = lora_m(
        _up(vl_in.numpy()[:, None, :, :]), _up(state.numpy()[:, None, :, :]),
        _up(noisy_a.numpy()[:, None, :, :]), _up(act_time_sin.numpy()[:, None, :, :]),
        _up(dit_time_proj.numpy()[:, None, None, :]), vl_sa_m, img_cm, txt_cm, self_m,
    )
    masked_mse_loss(out2, _up(target.numpy()[:, None, :, :]), lm, valid_count=float(B * T_act * D_a)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    opt.step()
    old_w = pt_ah.model.transformer_blocks[0].attn1.to_q.weight.detach().clone()
    tt_m.export_to_groot_policy(fake_policy)
    assert not torch.allclose(old_w, pt_ah.model.transformer_blocks[0].attn1.to_q.weight, atol=1e-6)


@pytest.mark.tt
def test_fineart_vla_joint_ki_and_lora(bh_device):
    import ttml
    import ttnn
    from tt_lerobot.models.joint_vla_ttml import JointTextActionVLATTML, JointVLATTMLConfig
    from tt_lerobot.models.pi05_ttml import PI05TTMLConfig
    from tt_lerobot.ops.attention import make_attention_mask_tensor
    from tt_lerobot.ops.rope import build_hf_rope_cos_sin

    np.random.seed(4)
    B, S_p, S_s = 2, 16, 8
    pi_cfg = PI05TTMLConfig(
        vlm_width=128,
        vlm_mlp_dim=256,
        expert_width=128,
        expert_mlp_dim=256,
        depth=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        max_action_dim=8,
        chunk_size=S_s,
        train_expert_only=False,
        knowledge_insulation=True,
        include_vlm_layers=True,
    )
    j_cfg = JointVLATTMLConfig(pi05=pi_cfg, vocab_size=128, flow_loss_weight=10.0, text_loss_weight=1.0)
    model = JointTextActionVLATTML(j_cfg)
    lora_m = model.inject_vlm_lora(rank=4, alpha=8.0)
    lora_m.train()

    def _up(arr):
        t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(arr, np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
        t.set_requires_grad(False)
        return t

    prefix_embs = _up(np.random.randn(B, 1, S_p, 128).astype(np.float32))
    noisy_act = _up(np.random.randn(B, 1, S_s, 8).astype(np.float32))
    time_sin = _up(np.random.randn(B, 1, 1, 128).astype(np.float32))
    target_v = _up(np.random.randn(B, 1, S_s, 8).astype(np.float32))
    act_mask = _up(np.ones((B, 1, S_s, 8), np.float32))
    mask_p = make_attention_mask_tensor(np.ones((B, S_p, S_p), dtype=bool))
    mask_a = make_attention_mask_tensor(np.ones((B, S_s, S_p + S_s), dtype=bool))
    cos_p, sin_p = build_hf_rope_cos_sin(np.tile(np.arange(S_p), (B, 1)), 32)
    cos_e, sin_e = build_hf_rope_cos_sin(np.tile(np.arange(S_p, S_p + S_s), (B, 1)), 32)

    txt_targets = ttml.autograd.Tensor.from_numpy(
        np.random.randint(0, 128, size=(B, 8), dtype=np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
    )
    txt_mask = _up(np.ones((B, 1, 8, 1), np.float32))

    opt = ttml.optimizers.AdamW(
        model.trainable_parameters(),
        ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True),
    )
    opt.zero_grad()
    v_pred, t_logits = model.forward_joint(
        noisy_act, time_sin, mask_a, cos_e, sin_e,
        prefix_embs=prefix_embs, mask_prefix=mask_p, cos_prefix=cos_p, sin_prefix=sin_p,
        text_slice_start=8, text_slice_end=16,
    )
    total, fl, tl = model.compute_joint_loss(
        v_pred, target_v, act_mask, float(B * S_s * 8), t_logits, txt_targets, txt_mask, float(B * 8)
    )
    total.backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    opt.step()

    fl_val = float(fl.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
    tl_val = float(tl.to_numpy(ttnn.DataType.FLOAT32).reshape(-1)[0])
    assert np.isfinite(fl_val) and fl_val > 0.0
    assert np.isfinite(tl_val) and tl_val > 0.0


@pytest.mark.tt
def test_grpc_hil_serl_live_blackhole_loopback(bh_device, tmp_path: Path):
    from tt_lerobot.rl.hil_serl import (
        HILSERLActorConfig,
        HILSERLLearnerConfig,
        TTHILSERLActor,
        TTHILSERLLearner,
    )

    learner_cfg = HILSERLLearnerConfig(
        host="127.0.0.1",
        port=0,  # OS assigns an open ephemeral port
        obs_dim=8,
        action_dim=2,
        hidden_dim=32,
        num_critics=2,
        batch_size=16,
        online_steps=10,
        min_buffer_size=16,
        push_freq=2,
        seconds_between_pushes=0.02,
        output_dir=str(tmp_path / "hil_serl"),
    )
    learner = TTHILSERLLearner(learner_cfg)
    port = learner.start_grpc_server()

    actor_cfg = HILSERLActorConfig(
        learner_host="127.0.0.1",
        learner_port=port,
        obs_dim=8,
        action_dim=2,
        hidden_dim=32,
        num_episodes=4,
        max_steps_per_episode=12,
        push_batch_size=8,
        intervention_prob=0.25,
    )
    actor = TTHILSERLActor(actor_cfg)
    actor_result = {}
    actor_err = []

    def _run_actor():
        try:
            actor_result.update(actor.run())
        except BaseException as exc:
            actor_err.append(exc)

    t = threading.Thread(target=_run_actor, daemon=True)
    t.start()
    try:
        learner_summary = learner.run(manage_device=False, timeout_s=30.0)
        t.join(timeout=20.0)
    finally:
        learner.stop_grpc_server()

    assert not actor_err, f"Actor failed: {actor_err[0]}"
    assert learner_summary["steps"] == 10
    assert learner_summary["received_transitions"] >= 16
    assert learner_summary["received_interventions"] >= 1
    assert learner_summary["param_pushes"] >= 2
    assert actor_result["transitions_sent"] >= 16
    assert actor_result["interactions_sent"] == 4
    assert actor_result["param_updates_received"] >= 1
    assert Path(learner_summary["checkpoint_path"]).is_file()


@pytest.mark.tt
@pytest.mark.multichip
def test_track4_4chip_fsdp_all_5_policies():
    """Verify 4-chip FSDP sharding + forward + backward + optimizer step + unsharded export on QuietBox 2."""
    import subprocess
    import sys

    code = r"""
import types, numpy as np, torch, ttml, ttnn
from lerobot.policies.xvla.soft_transformer import SoftPromptedTransformer, timestep_embedding
from lerobot.policies.vla_jepa.action_head import VLAJEPAActionHead
from lerobot.policies.vla_jepa.configuration_vla_jepa import VLAJEPAConfig
from lerobot.policies.g05.modeling_g05 import G05ActionExpert
from lerobot.policies.groot.groot_n1_7 import GR00TN17ActionHead, GR00TN17Config
from tt_lerobot.models.model_utils import apply_fsdp_to_model
from tt_lerobot.models.xvla_ttml import XVLASoftTransformerTTML, XVLATTMLConfig
from tt_lerobot.models.vla_jepa_ttml import VLAJEPADiTTTML, VLAJEPATTMLConfig
from tt_lerobot.models.g05_ttml import G05ActionExpertTTML, G05TTMLConfig, g05_time_sinusoidal_embedding
from tt_lerobot.models.groot_ttml import GR00TN17ActionHeadTTML, GR00TTTMLConfig
from tt_lerobot.models.joint_vla_ttml import JointTextActionVLATTML, JointVLATTMLConfig
from tt_lerobot.models.pi05_ttml import PI05TTMLConfig
from tt_lerobot.ops.attention import make_attention_mask_tensor
from tt_lerobot.ops.losses import masked_mse_loss
from tt_lerobot.ops.rope import build_hf_rope_cos_sin

ttml.open_device_mesh(ttml.Mesh((1, 4), ('tp', 'fsdp')))
try:
    mesh = ttml.mesh()
    dp_mapper = mesh.axis_mapper('fsdp', tdim=0)
    B = 4
    def _up(arr):
        t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(arr, np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, dp_mapper)
        t.set_requires_grad(False)
        return t

    # 1. X-VLA 4-chip FSDP
    pt_tr = SoftPromptedTransformer(hidden_size=128, multi_modal_input_size=128, depth=2, num_heads=4, mlp_ratio=2.0, num_domains=4, dim_action=8, dim_propio=8, len_soft_prompts=4, dim_time=16, max_len_seq=64).eval()
    fp_x = types.SimpleNamespace(model=types.SimpleNamespace(transformer=pt_tr, dim_action=8, dim_proprio=8, chunk_size=8), config=types.SimpleNamespace(action_feature=types.SimpleNamespace(shape=(8,))))
    xm = XVLASoftTransformerTTML(XVLATTMLConfig.from_xvla_policy(fp_x, domain_id=0)); xm.load_from_xvla_policy(fp_x)
    nx = apply_fsdp_to_model(xm, mesh_axis='fsdp'); assert nx > 0
    opt = ttml.optimizers.AdamW(xm.trainable_parameters(), ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True))
    opt.zero_grad()
    out = xm(_up(np.random.randn(B, 1, 8, 32)), _up(np.random.randn(B, 1, 8, 128)), _up(np.random.randn(B, 1, 8, 128)), make_attention_mask_tensor(np.ones((B, 28, 28), bool), mapper=dp_mapper), num_actions=8)
    masked_mse_loss(out, _up(np.random.randn(B, 1, 8, 8)), _up(np.ones((B, 1, 8, 8))), valid_count=64.0).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph(); opt.step()
    xm.export_to_xvla_policy(fp_x)
    print(f'4-chip FSDP xvla PASS ({nx} sharded)', flush=True)

    # 2. VLA-JEPA 4-chip FSDP
    cfg_v = VLAJEPAConfig(action_dim=7, state_dim=8, chunk_size=8, n_action_steps=8, action_model_type='DiT-test', action_num_heads=4, action_attention_head_dim=32, action_hidden_size=128, action_num_layers=2, action_dropout=0.0, num_embodied_action_tokens_per_instruction=4, action_max_seq_len=64)
    pt_vj = VLAJEPAActionHead(cfg_v, cross_attention_dim=128).eval()
    fp_v = types.SimpleNamespace(model=types.SimpleNamespace(action_model=pt_vj), config=cfg_v)
    vm = VLAJEPADiTTTML(VLAJEPATTMLConfig.from_vla_jepa_policy(fp_v)); vm.load_from_vla_jepa_policy(fp_v)
    nv = apply_fsdp_to_model(vm, mesh_axis='fsdp'); assert nv > 0
    opt = ttml.optimizers.AdamW(vm.trainable_parameters(), ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True))
    opt.zero_grad()
    out = vm(_up(np.random.randn(B, 1, 8, 7)), _up(np.random.randn(B, 1, 8, 128)), _up(np.random.randn(B, 1, 1, 256)), _up(np.random.randn(B, 1, 12, 128)), make_attention_mask_tensor(np.ones((B, 13, 12), bool), mapper=dp_mapper), make_attention_mask_tensor(np.ones((B, 13, 13), bool), mapper=dp_mapper), state=_up(np.random.randn(B, 1, 1, 8)))
    masked_mse_loss(out, _up(np.random.randn(B, 1, 8, 7)), _up(np.ones((B, 1, 8, 7))), valid_count=56.0).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph(); opt.step()
    vm.export_to_vla_jepa_policy(fp_v)
    print(f'4-chip FSDP vla_jepa PASS ({nv} sharded)', flush=True)

    # 3. G0.5 4-chip FSDP
    vals = {'hidden_size': 128, 'intermediate_size': 256, 'num_hidden_layers': 2, 'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 32, 'rms_norm_eps': 1e-6, 'max_position_embeddings': 1024, 'input_dim': 14, 'output_dim': 14, 'attention_bias': False, 'hidden_act': 'silu', 'rope_parameters': {'rope_type': 'default', 'rope_theta': 10000.0, 'partial_rotary_factor': 0.5}, 'layer_types': ['full_attention', 'full_attention']}
    pt_ae = G05ActionExpert(vals).eval()
    fp_g = types.SimpleNamespace(backend=types.SimpleNamespace(model=types.SimpleNamespace(action_expert=pt_ae), model_config={'fm': {'flow_sig_min': 0.001, 'fm_weight': 1.0}}), config=types.SimpleNamespace(chunk_size=8))
    gm = G05ActionExpertTTML(G05TTMLConfig.from_g05_policy(fp_g)); gm.load_from_g05_policy(fp_g)
    ng = apply_fsdp_to_model(gm, mesh_axis='fsdp'); assert ng > 0
    opt = ttml.optimizers.AdamW(gm.trainable_parameters(), ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True))
    opt.zero_grad()
    pkv = [(_up(np.random.randn(B, 2, 8, 32)), _up(np.random.randn(B, 2, 8, 32))) for _ in range(2)]
    msks = [make_attention_mask_tensor(np.ones((B, 8, 16), bool), mapper=dp_mapper) for _ in range(2)]
    cos_g, sin_g = build_hf_rope_cos_sin(np.tile(np.arange(8, 16), (B, 1)), 16, mapper=dp_mapper)
    out = gm(_up(np.random.randn(B, 1, 8, 14)), _up(g05_time_sinusoidal_embedding(np.full(B, 0.5), 128)), pkv, msks, cos_g, sin_g)
    masked_mse_loss(out, _up(np.random.randn(B, 1, 8, 14)), _up(np.ones((B, 1, 8, 14))), valid_count=112.0).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph(); opt.step()
    gm.export_to_g05_policy(fp_g)
    print(f'4-chip FSDP g05 PASS ({ng} sharded)', flush=True)

    # 4. GR00T N1.7 4-chip FSDP
    g_cfg = GR00TN17Config(backbone_embedding_dim=128, hidden_size=128, input_embedding_dim=128, max_state_dim=8, max_action_dim=8, action_horizon=8, state_history_length=1, add_pos_embed=True, use_vlln=True, max_seq_len=64, use_alternate_vl_dit=True, attend_text_every_n_blocks=2, state_dropout_prob=0.0, max_num_embodiments=4, diffusion_model_cfg={'positional_embeddings': None, 'num_layers': 2, 'num_attention_heads': 4, 'attention_head_dim': 32, 'norm_type': 'ada_norm', 'dropout': 0.0, 'final_dropout': False, 'output_dim': 128, 'interleave_self_attention': True, 'activation_fn': 'gelu-approximate'}, vl_self_attention_cfg={'positional_embeddings': None, 'num_layers': 1, 'num_attention_heads': 4, 'attention_head_dim': 32, 'dropout': 0.0, 'final_dropout': False, 'activation_fn': 'gelu-approximate'})
    pt_gr = GR00TN17ActionHead(g_cfg).eval()
    fp_gr = types.SimpleNamespace(_groot_model=types.SimpleNamespace(action_head=pt_gr))
    grm = GR00TN17ActionHeadTTML(GR00TTTMLConfig.from_groot_policy(fp_gr, embodiment_id=0)); grm.load_from_groot_policy(fp_gr)
    ngr = apply_fsdp_to_model(grm, mesh_axis='fsdp'); assert ngr > 0
    opt = ttml.optimizers.AdamW(grm.trainable_parameters(), ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True))
    opt.zero_grad()
    out = grm(_up(np.random.randn(B, 1, 12, 128)), _up(np.random.randn(B, 1, 1, 8)), _up(np.random.randn(B, 1, 8, 8)), _up(np.random.randn(B, 1, 8, 128)), _up(np.random.randn(B, 1, 1, 256)), make_attention_mask_tensor(np.ones((B, 12, 12), bool), mapper=dp_mapper), make_attention_mask_tensor(np.ones((B, 9, 12), bool), mapper=dp_mapper), make_attention_mask_tensor(np.ones((B, 9, 12), bool), mapper=dp_mapper), make_attention_mask_tensor(np.ones((B, 9, 9), bool), mapper=dp_mapper))
    masked_mse_loss(out, _up(np.random.randn(B, 1, 8, 8)), _up(np.ones((B, 1, 8, 8))), valid_count=64.0).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph(); opt.step()
    grm.export_to_groot_policy(fp_gr)
    print(f'4-chip FSDP groot PASS ({ngr} sharded)', flush=True)

    # 5. FineART-VLA Joint System 2 + System 1 4-chip FSDP
    pi_cfg = PI05TTMLConfig(vlm_width=128, vlm_mlp_dim=256, expert_width=128, expert_mlp_dim=256, depth=2, num_heads=4, num_kv_heads=2, head_dim=32, max_action_dim=8, chunk_size=8, train_expert_only=False, knowledge_insulation=True, include_vlm_layers=True)
    fm = JointTextActionVLATTML(JointVLATTMLConfig(pi05=pi_cfg, vocab_size=128, flow_loss_weight=10.0, text_loss_weight=1.0))
    nf = apply_fsdp_to_model(fm, mesh_axis='fsdp'); assert nf > 0
    opt = ttml.optimizers.AdamW(fm.trainable_parameters(), ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, stochastic_rounding=True))
    opt.zero_grad()
    cos_p, sin_p = build_hf_rope_cos_sin(np.tile(np.arange(16), (B, 1)), 32, mapper=dp_mapper)
    cos_e, sin_e = build_hf_rope_cos_sin(np.tile(np.arange(16, 24), (B, 1)), 32, mapper=dp_mapper)
    vp, tl = fm.forward_joint(_up(np.random.randn(B, 1, 8, 8)), _up(np.random.randn(B, 1, 1, 128)), make_attention_mask_tensor(np.ones((B, 8, 24), bool), mapper=dp_mapper), cos_e, sin_e, prefix_embs=_up(np.random.randn(B, 1, 16, 128)), mask_prefix=make_attention_mask_tensor(np.ones((B, 16, 16), bool), mapper=dp_mapper), cos_prefix=cos_p, sin_prefix=sin_p, text_slice_start=8, text_slice_end=16)
    tt_tgt = ttml.autograd.Tensor.from_numpy(np.random.randint(0, 128, size=(B, 8), dtype=np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, dp_mapper)
    tot, _, _ = fm.compute_joint_loss(vp, _up(np.random.randn(B, 1, 8, 8)), _up(np.ones((B, 1, 8, 8))), 64.0, tl, tt_tgt, _up(np.ones((B, 1, 8, 1))), 8.0)
    tot.backward(False); ttml.autograd.AutoContext.get_instance().reset_graph(); opt.step()
    print(f'4-chip FSDP fineart_vla PASS ({nf} sharded)', flush=True)
finally:
    ttml.close_device_mesh()
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"4-chip FSDP failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    for name in ("xvla", "vla_jepa", "g05", "groot", "fineart_vla"):
        assert f"4-chip FSDP {name} PASS" in res.stdout, res.stdout
