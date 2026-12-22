"""Clean standalone fp32 PyTorch reference of all 5 LaWAM inference stages (for exact per-stage PCC verification)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .config import (
    DINOV3_ACTIVE_LAYERS,
    DINOV3_EPS,
    DINOV3_HEAD_DIM,
    DINOV3_HEADS,
    DINOV3_HIDDEN,
    DIT_ACTION_DIM,
    DIT_ACTION_HORIZON,
    DIT_BLK_EPS,
    DIT_DIM,
    DIT_HEAD_DIM,
    DIT_HEADS,
    DIT_LAYERS,
    DIT_OUT_EPS,
    DIT_TIMESTEP_BUCKETS,
    LAM_DEC_ADALN_EPS,
    LAM_DEC_DIM,
    LAM_DEC_HEAD_DIM,
    LAM_DEC_HEADS,
    LAM_DEC_LAST_LN_EPS,
    LAM_DEC_LAYERS,
    QWEN_LLM_EPS,
    QWEN_LLM_HEAD_DIM,
    QWEN_LLM_HEADS,
    QWEN_LLM_KV_HEADS,
    QWEN_LLM_LAYERS,
    QWEN_VISION_DEEPSTACK_IDX,
    QWEN_VISION_DEPTH,
    QWEN_VISION_EPS,
    QWEN_VISION_HEAD_DIM,
    QWEN_VISION_HEADS,
    QWEN_VISION_HIDDEN,
)
from .preprocess import (
    FormattedPrompt,
    dinov3_rope_table_padded,
    fold_temporal_patch_weight,
    llm_1d_rope_table,
    llm_causal_mask,
    vision_pos_embeds,
    vision_rope_tables,
)
from .weights import LaWAMWeights


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.detach().float().reshape(-1)
    y = b.detach().float().reshape(-1)
    vx = x - x.mean()
    vy = y - y.mean()
    denom = vx.norm() * vy.norm()
    if denom.item() == 0.0:
        return 1.0 if torch.allclose(x, y) else 0.0
    return float((vx @ vy / denom).item())


def _rot_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _apply_rope_table(x: torch.Tensor, rope_tbl: torch.Tensor) -> torch.Tensor:
    """``x [H, S, D]``, ``rope_tbl [S, 2*D]`` = ``cos | signed_sin``."""
    d = x.shape[-1]
    h = d // 2
    cs = rope_tbl[:, :d]
    ss = rope_tbl[:, d:]
    partner = torch.cat([x[..., h:], x[..., :h]], dim=-1)
    return x * cs + partner * ss


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def run_qwen_vision_ref(weights: LaWAMWeights, pix_qwen: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Stage 1 fp32 reference: ``pix_qwen [2, 1, 256, 768]`` -> ``(img [128, 2048], [deep0..2])``."""
    P = "model.policy_backend.vlm.model.visual."
    f = lambda k: weights.get(P + k).float()
    pix = pix_qwen.float().reshape(512, 768)
    wp = fold_temporal_patch_weight(f("patch_embed.proj.weight"))  # [1024, 768]
    grid = torch.tensor([[1, 16, 16], [1, 16, 16]])
    pos = vision_pos_embeds(f("pos_embed.weight"), grid)
    x = pix @ wp.t() + f("patch_embed.proj.bias") + pos

    cos1, sin1 = vision_rope_tables(torch.tensor([[1, 16, 16]]))
    cos = torch.cat([cos1, cos1], dim=0)
    sin = torch.cat([sin1, sin1], dim=0)

    def _merge(h: torch.Tensor, name: str, post_shuffle: bool) -> torch.Tensor:
        nw, nb = f(name + "norm.weight"), f(name + "norm.bias")
        if post_shuffle:
            h = h.reshape(-1, 4 * QWEN_VISION_HIDDEN)
            h = F.layer_norm(h, (4 * QWEN_VISION_HIDDEN,), nw, nb, QWEN_VISION_EPS)
        else:
            h = F.layer_norm(h, (QWEN_VISION_HIDDEN,), nw, nb, QWEN_VISION_EPS)
            h = h.reshape(-1, 4 * QWEN_VISION_HIDDEN)
        h = F.gelu(F.linear(h, f(name + "linear_fc1.weight"), f(name + "linear_fc1.bias")))
        return F.linear(h, f(name + "linear_fc2.weight"), f(name + "linear_fc2.bias"))

    deep: List[torch.Tensor] = []
    for i in range(QWEN_VISION_DEPTH):
        b = f"blocks.{i}."
        h = F.layer_norm(x, (QWEN_VISION_HIDDEN,), f(b + "norm1.weight"), f(b + "norm1.bias"), QWEN_VISION_EPS)
        qkv = F.linear(h, f(b + "attn.qkv.weight"), f(b + "attn.qkv.bias"))
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(512, QWEN_VISION_HEADS, QWEN_VISION_HEAD_DIM).transpose(0, 1)
        k = k.reshape(512, QWEN_VISION_HEADS, QWEN_VISION_HEAD_DIM).transpose(0, 1)
        v = v.reshape(512, QWEN_VISION_HEADS, QWEN_VISION_HEAD_DIM).transpose(0, 1)
        q = q * cos + _rot_half(q) * sin
        k = k * cos + _rot_half(k) * sin
        o = torch.empty_like(q)
        for c in range(2):
            sl = slice(256 * c, 256 * (c + 1))
            sc = (q[:, sl] @ k[:, sl].transpose(-1, -2)) * (QWEN_VISION_HEAD_DIM ** -0.5)
            o[:, sl] = torch.softmax(sc, dim=-1) @ v[:, sl]
        o = o.transpose(0, 1).reshape(512, QWEN_VISION_HIDDEN)
        x = x + F.linear(o, f(b + "attn.proj.weight"), f(b + "attn.proj.bias"))
        h2 = F.layer_norm(x, (QWEN_VISION_HIDDEN,), f(b + "norm2.weight"), f(b + "norm2.bias"), QWEN_VISION_EPS)
        ff = F.gelu(F.linear(h2, f(b + "mlp.linear_fc1.weight"), f(b + "mlp.linear_fc1.bias")), approximate="tanh")
        x = x + F.linear(ff, f(b + "mlp.linear_fc2.weight"), f(b + "mlp.linear_fc2.bias"))
        if i in QWEN_VISION_DEEPSTACK_IDX:
            deep.append(_merge(x, f"deepstack_merger_list.{QWEN_VISION_DEEPSTACK_IDX.index(i)}.", True))
    img = _merge(x, "merger.", False)
    return img, deep


def run_qwen_prefix_ref(
    weights: LaWAMWeights,
    prompt: FormattedPrompt,
    img: torch.Tensor,
    deep: List[torch.Tensor],
) -> torch.Tensor:
    """Stage 2 fp32 reference: 16L Qwen3-VL LM + final RMSNorm -> ``h_vlm [S_b, 2048]``."""
    P = "model.policy_backend.vlm.model.language_model."
    f = lambda k: weights.get(P + k).float()
    s = prompt.bucket
    x = prompt.text_rows.float() + prompt.place.float() @ img.float()
    rope = llm_1d_rope_table(s)
    mask = llm_causal_mask(s)

    for i in range(QWEN_LLM_LAYERS):
        b = f"layers.{i}."
        h = _rms_norm(x, f(b + "input_layernorm.weight"), QWEN_LLM_EPS)
        q = F.linear(h, f(b + "self_attn.q_proj.weight")).reshape(s, QWEN_LLM_HEADS, QWEN_LLM_HEAD_DIM).transpose(0, 1)
        k = F.linear(h, f(b + "self_attn.k_proj.weight")).reshape(s, QWEN_LLM_KV_HEADS, QWEN_LLM_HEAD_DIM).transpose(0, 1)
        v = F.linear(h, f(b + "self_attn.v_proj.weight")).reshape(s, QWEN_LLM_KV_HEADS, QWEN_LLM_HEAD_DIM).transpose(0, 1)
        q = _apply_rope_table(_rms_norm(q, f(b + "self_attn.q_norm.weight"), QWEN_LLM_EPS), rope)
        k = _apply_rope_table(_rms_norm(k, f(b + "self_attn.k_norm.weight"), QWEN_LLM_EPS), rope)
        k2, v2 = k.repeat_interleave(2, 0), v.repeat_interleave(2, 0)
        sc = (q @ k2.transpose(-1, -2)) * (QWEN_LLM_HEAD_DIM ** -0.5) + mask
        o = (torch.softmax(sc, dim=-1) @ v2).transpose(0, 1).reshape(s, -1)
        x = x + F.linear(o, f(b + "self_attn.o_proj.weight"))
        h2 = _rms_norm(x, f(b + "post_attention_layernorm.weight"), QWEN_LLM_EPS)
        ff = F.silu(F.linear(h2, f(b + "mlp.gate_proj.weight"))) * F.linear(h2, f(b + "mlp.up_proj.weight"))
        x = x + F.linear(ff, f(b + "mlp.down_proj.weight"))
        if i < 3:
            x = x + prompt.place.float() @ deep[i].float()

    return _rms_norm(x, f("norm.weight"), QWEN_LLM_EPS)


def run_dinov3_ref(weights: LaWAMWeights, pix_dino: torch.Tensor) -> torch.Tensor:
    """Stage 3 fp32 reference: 11L permuted DINOv3-B/16 -> ``h_t [256, 768]``."""
    P = "model.policy_backend.lam.vision_encoder.model."
    f = lambda k: weights.get(P + k).float()
    pix = pix_dino.float().reshape(288, 768)
    wp = f("embeddings.patch_embeddings.weight").reshape(768, 768)
    bp = f("embeddings.patch_embeddings.bias")
    posb = torch.zeros(288, 768, dtype=torch.float32)
    posb[:256] = bp[None]
    posb[256] = f("embeddings.cls_token").reshape(768)
    posb[257:261] = f("embeddings.register_tokens").reshape(4, 768)

    x = pix @ wp.t() + posb
    rope = dinov3_rope_table_padded()
    k_mask = torch.zeros(288, dtype=torch.float32)
    k_mask[261:] = -1e9

    for i in range(DINOV3_ACTIVE_LAYERS):
        b = f"model.layer.{i}."
        h = F.layer_norm(x, (DINOV3_HIDDEN,), f(b + "norm1.weight"), f(b + "norm1.bias"), DINOV3_EPS)
        q = F.linear(h, f(b + "attention.q_proj.weight"), f(b + "attention.q_proj.bias"))
        k = F.linear(h, f(b + "attention.k_proj.weight"), None)
        v = F.linear(h, f(b + "attention.v_proj.weight"), f(b + "attention.v_proj.bias"))
        q = _apply_rope_table(q.reshape(288, DINOV3_HEADS, DINOV3_HEAD_DIM).transpose(0, 1), rope)
        k = _apply_rope_table(k.reshape(288, DINOV3_HEADS, DINOV3_HEAD_DIM).transpose(0, 1), rope)
        v = v.reshape(288, DINOV3_HEADS, DINOV3_HEAD_DIM).transpose(0, 1)
        sc = (q @ k.transpose(-1, -2)) * (DINOV3_HEAD_DIM ** -0.5) + k_mask[None, None, :]
        o = (torch.softmax(sc, dim=-1) @ v).transpose(0, 1).reshape(288, DINOV3_HIDDEN)
        o = F.linear(o, f(b + "attention.o_proj.weight"), f(b + "attention.o_proj.bias")) * f(b + "layer_scale1.lambda1")
        x = x + o
        h2 = F.layer_norm(x, (DINOV3_HIDDEN,), f(b + "norm2.weight"), f(b + "norm2.bias"), DINOV3_EPS)
        ff = F.linear(F.gelu(F.linear(h2, f(b + "mlp.up_proj.weight"), f(b + "mlp.up_proj.bias"))),
                      f(b + "mlp.down_proj.weight"), f(b + "mlp.down_proj.bias")) * f(b + "layer_scale2.lambda1")
        x = x + ff

    return F.layer_norm(x[:256], (DINOV3_HIDDEN,), None, None, DINOV3_EPS)


def fixed_2d_pos_embed(embed_dim: int = LAM_DEC_DIM, height: int = 16, width: int = 16) -> torch.Tensor:
    h_dim = embed_dim // 2
    w_dim = embed_dim - h_dim

    def _pe1d(dim: int, length: int) -> torch.Tensor:
        pos = torch.arange(length, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * -(math.log(10000.0) / dim))
        pe = torch.zeros(length, dim, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe

    pe_h = F.pad(_pe1d(h_dim, height)[:, None, :], (0, embed_dim - h_dim))
    pe_w = F.pad(_pe1d(w_dim, width)[None, :, :], (0, embed_dim - w_dim))
    return (pe_h + pe_w).reshape(height * width, embed_dim)


def run_lam_decoder_ref(
    weights: LaWAMWeights,
    h_vlm: torch.Tensor,
    prompt: FormattedPrompt,
    h_t: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stage 4 fp32 reference: ``VLMToLAMQFormer`` + 12L AdaLN ``LAMDecoderV2`` -> ``(pred_latent [1, 32], h_t1_pred [256, 768])``."""
    PQ = "model.policy_backend.vlm_to_lam."
    fq = lambda k: weights.get(PQ + k).float()
    h_act = h_vlm.float()[list(prompt.act_indices)]  # [8, 2048]
    q0 = fq("query").reshape(1, 32)
    qn = F.layer_norm(q0, (32,), fq("norm_qs.0.weight"), fq("norm_qs.0.bias"), 1e-5)
    kvn = F.layer_norm(h_act, (2048,), fq("norm_kvs.0.weight"), fq("norm_kvs.0.bias"), 1e-5)
    in_b = fq("cross_attns.0.in_proj_bias")
    bq, bk, bv = in_b[:32], in_b[32:64], in_b[64:96]
    q = F.linear(qn, fq("cross_attns.0.q_proj_weight"), bq).reshape(1, 8, 4).transpose(0, 1)
    k = F.linear(kvn, fq("cross_attns.0.k_proj_weight"), bk).reshape(8, 8, 4).transpose(0, 1)
    v = F.linear(kvn, fq("cross_attns.0.v_proj_weight"), bv).reshape(8, 8, 4).transpose(0, 1)
    att = (torch.softmax((q @ k.transpose(-1, -2)) * 0.5, dim=-1) @ v).transpose(0, 1).reshape(1, 32)
    q0 = q0 + F.linear(att, fq("cross_attns.0.out_proj.weight"), fq("cross_attns.0.out_proj.bias"))
    fn = F.layer_norm(q0, (32,), fq("ffns.0.0.weight"), fq("ffns.0.0.bias"), 1e-5)
    ff = F.linear(F.gelu(F.linear(fn, fq("ffns.0.1.weight"), fq("ffns.0.1.bias"))),
                  fq("ffns.0.4.weight"), fq("ffns.0.4.bias"))
    pred_latent = F.layer_norm(q0 + ff, (32,), fq("final_norm.weight"), fq("final_norm.bias"), 1e-5)

    PD = "model.policy_backend.lam.decoder."
    fd = lambda k: weights.get(PD + k).float()
    c = F.linear(pred_latent, fd("action_in_proj.weight"), fd("action_in_proj.bias"))  # [1, 1024]
    x = F.linear(h_t.float(), fd("project_input.weight"), fd("project_input.bias")) + fixed_2d_pos_embed()
    silu_c = F.silu(c)

    for i in range(LAM_DEC_LAYERS):
        b = f"dec_layers.{i}."
        mod = F.linear(silu_c, fd(b + "adaLN_modulation.1.weight"), fd(b + "adaLN_modulation.1.bias"))
        sh_a, sc_a, gt_a, sh_m, sc_m, gt_m = mod.chunk(6, dim=-1)
        xn = F.layer_norm(x, (LAM_DEC_DIM,), None, None, LAM_DEC_ADALN_EPS) * (1.0 + sc_a) + sh_a
        qkv = F.linear(xn, fd(b + "attn.in_proj_weight"), fd(b + "attn.in_proj_bias"))
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(256, LAM_DEC_HEADS, LAM_DEC_HEAD_DIM).transpose(0, 1)
        k = k.reshape(256, LAM_DEC_HEADS, LAM_DEC_HEAD_DIM).transpose(0, 1)
        v = v.reshape(256, LAM_DEC_HEADS, LAM_DEC_HEAD_DIM).transpose(0, 1)
        o = (torch.softmax((q @ k.transpose(-1, -2)) * (LAM_DEC_HEAD_DIM ** -0.5), dim=-1) @ v).transpose(0, 1).reshape(256, LAM_DEC_DIM)
        x = x + gt_a * F.linear(o, fd(b + "attn.out_proj.weight"), fd(b + "attn.out_proj.bias"))
        xn2 = F.layer_norm(x, (LAM_DEC_DIM,), None, None, LAM_DEC_ADALN_EPS) * (1.0 + sc_m) + sh_m
        ff = F.linear(F.gelu(F.linear(xn2, fd(b + "ffn.0.weight"), fd(b + "ffn.0.bias"))),
                      fd(b + "ffn.3.weight"), fd(b + "ffn.3.bias"))
        x = x + gt_m * ff

    out = F.linear(x, fd("project_output.weight"), fd("project_output.bias"))
    out = F.layer_norm(out, (768,), fd("last_ln.weight"), fd("last_ln.bias"), LAM_DEC_LAST_LN_EPS)
    return pred_latent, out


def continuous_time_emb(action_hz: float = 20.0, horizon: int = DIT_ACTION_HORIZON, dim: int = DIT_DIM) -> torch.Tensor:
    t = torch.arange(horizon, dtype=torch.float32) / float(action_hz)
    half = dim // 2
    freq_idx = torch.arange(half, dtype=torch.float32)
    freqs = torch.exp(-math.log(10000.0) * freq_idx / float(half - 1))
    ang = t[:, None] * freqs[None, :]
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


def compute_dit_step_modulations(weights: LaWAMWeights, num_steps: int) -> torch.Tensor:
    """Precompute ``[num_steps, 17, 2, 1024]`` fp32 ``(1 + scale, shift)`` for blocks 0..15 and output head (16).
    Notice: for blocks 0..15, ``AdaLayerNorm`` splits ``(scale, shift)``; for output head, ``proj_out_1`` splits
    ``(shift, scale)`` — normalized here so index 0 is ALWAYS ``1 + scale`` and index 1 is ALWAYS ``shift``!"""
    P = "model.policy_backend.flow.DiT."
    f = lambda k: weights.get(P + k).float()
    w1 = f("timestep_encoder.timestep_embedder.linear_1.weight")
    b1 = f("timestep_encoder.timestep_embedder.linear_1.bias")
    w2 = f("timestep_encoder.timestep_embedder.linear_2.weight")
    b2 = f("timestep_encoder.timestep_embedder.linear_2.bias")

    half = 128
    # Diffusers Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1)
    exponent = -math.log(10000.0) * torch.arange(0, half, dtype=torch.float32) / float(half - 1)
    freqs = torch.exp(exponent)

    out = torch.zeros(num_steps, DIT_LAYERS + 1, 2, DIT_DIM, dtype=torch.float32)
    for step in range(num_steps):
        t_disc = min(DIT_TIMESTEP_BUCKETS - 1, max(0, int((step / float(num_steps)) * DIT_TIMESTEP_BUCKETS)))
        ang = float(t_disc) * freqs
        proj = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)  # flip_sin_to_cos=True
        temb = F.linear(F.silu(F.linear(proj, w1, b1)), w2, b2)  # [1024]
        st = F.silu(temb)
        for l in range(DIT_LAYERS):
            lw = f(f"transformer_blocks.{l}.norm1.linear.weight")
            lb = f(f"transformer_blocks.{l}.norm1.linear.bias")
            sc, sh = F.linear(st, lw, lb).chunk(2, dim=-1)
            out[step, l, 0] = 1.0 + sc
            out[step, l, 1] = sh
        osh, osc = F.linear(st, f("proj_out_1.weight"), f("proj_out_1.bias")).chunk(2, dim=-1)
        out[step, DIT_LAYERS, 0] = 1.0 + osc
        out[step, DIT_LAYERS, 1] = osh
    return out


def run_dit_ref(
    weights: LaWAMWeights,
    h_vlm: torch.Tensor,
    prompt: FormattedPrompt,
    h_t: torch.Tensor,
    h_t1_pred: torch.Tensor,
    noise32: torch.Tensor,
    *,
    num_steps: int = 10,
    embodiment_id: int = 25,
    action_hz: float = 20.0,
) -> torch.Tensor:
    """Stage 5 fp32 reference: ``enc_vlm`` + 16L ``AlternateVLDiT`` x ``num_steps`` Euler -> ``[8, 32]`` normalized actions."""
    P = "model.policy_backend.flow."
    f = lambda k: weights.get(P + k).float()
    s_b = prompt.bucket
    cond_vlm = F.layer_norm(
        F.linear(h_vlm.float(), f("enc_vlm.net.0.weight"), f("enc_vlm.net.0.bias")),
        (768,), f("enc_vlm.net.1.weight"), f("enc_vlm.net.1.bias"), 1e-5,
    )  # [S_b, 768]
    cond_img = torch.cat([h_t.float(), h_t1_pred.float()], dim=0)  # [512, 768]
    vlm_mask = prompt.vlm_key_mask[0]  # [S_b]

    # Precompute cross K, V
    cross_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for l in range(0, DIT_LAYERS, 2):
        src = cond_vlm if (l % 4 == 0) else cond_img
        n_k = src.shape[0]
        b = f"DiT.transformer_blocks.{l}.attn1."
        kk = F.linear(src, f(b + "to_k.weight"), f(b + "to_k.bias")).reshape(n_k, DIT_HEADS, DIT_HEAD_DIM).transpose(0, 1)
        vv = F.linear(src, f(b + "to_v.weight"), f(b + "to_v.bias")).reshape(n_k, DIT_HEADS, DIT_HEAD_DIM).transpose(0, 1)
        cross_kv[l] = (kk, vv)

    mod = compute_dit_step_modulations(weights, num_steps)
    pos_emb = continuous_time_emb(action_hz, DIT_ACTION_HORIZON, DIT_DIM)  # [8, 1024]

    e = int(embodiment_id)
    ew1, eb1 = f("action_encoder.W1.W")[e], f("action_encoder.W1.b")[e]
    ew2, eb2 = f("action_encoder.W2.W")[e], f("action_encoder.W2.b")[e]
    dw1, db1 = f("action_decoder.layer1.W")[e], f("action_decoder.layer1.b")[e]
    dw2, db2 = f("action_decoder.layer2.W")[e], f("action_decoder.layer2.b")[e]
    po2w, po2b = f("DiT.proj_out_2.weight"), f("DiT.proj_out_2.bias")

    x_t = noise32.float().reshape(32, 32)[:DIT_ACTION_HORIZON, :DIT_ACTION_DIM].clone()
    dt = 1.0 / float(num_steps)

    for step in range(num_steps):
        x = F.silu(x_t @ ew1 + eb1) @ ew2 + eb2  # [8, 1024]
        for l in range(DIT_LAYERS):
            b = f"DiT.transformer_blocks.{l}."
            s1, sh1 = mod[step, l, 0], mod[step, l, 1]
            hn = F.layer_norm(x, (DIT_DIM,), None, None, DIT_BLK_EPS) * s1 + sh1 + pos_emb
            q = F.linear(hn, f(b + "attn1.to_q.weight"), f(b + "attn1.to_q.bias")).reshape(DIT_ACTION_HORIZON, DIT_HEADS, DIT_HEAD_DIM).transpose(0, 1)
            if l % 2 == 0:
                kk, vv = cross_kv[l]
                sc = (q @ kk.transpose(-1, -2)) * (DIT_HEAD_DIM ** -0.5)
                if l % 4 == 0:
                    sc = sc + vlm_mask[None, None, :]
            else:
                kk = F.linear(hn, f(b + "attn1.to_k.weight"), f(b + "attn1.to_k.bias")).reshape(DIT_ACTION_HORIZON, DIT_HEADS, DIT_HEAD_DIM).transpose(0, 1)
                vv = F.linear(hn, f(b + "attn1.to_v.weight"), f(b + "attn1.to_v.bias")).reshape(DIT_ACTION_HORIZON, DIT_HEADS, DIT_HEAD_DIM).transpose(0, 1)
                sc = (q @ kk.transpose(-1, -2)) * (DIT_HEAD_DIM ** -0.5)
            o = (torch.softmax(sc, dim=-1) @ vv).transpose(0, 1).reshape(DIT_ACTION_HORIZON, DIT_DIM)
            x = x + F.linear(o, f(b + "attn1.to_out.0.weight"), f(b + "attn1.to_out.0.bias"))
            hn3 = F.layer_norm(x, (DIT_DIM,), None, None, DIT_BLK_EPS)
            ff = F.gelu(F.linear(hn3, f(b + "ff.net.0.proj.weight"), f(b + "ff.net.0.proj.bias")), approximate="tanh")
            x = x + F.linear(ff, f(b + "ff.net.2.weight"), f(b + "ff.net.2.bias"))
        so, sho = mod[step, DIT_LAYERS, 0], mod[step, DIT_LAYERS, 1]
        xo = F.layer_norm(x, (DIT_DIM,), None, None, DIT_OUT_EPS) * so + sho
        out = F.linear(xo, po2w, po2b)
        v = F.relu(out @ dw1 + db1) @ dw2 + db2
        x_t = x_t + dt * v
    return x_t
