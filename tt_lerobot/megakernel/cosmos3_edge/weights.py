"""Cosmos3-Edge weight loader, exact algebraic folding, 8-bank Blackhole bfp8 arena packer, & Wan2.2 VAE encoder.

Linux 7.0 + TT-KMD 2.9.0 safety: every tensor loaded from ``model.safetensors`` is cloned out of
the file mmap into anonymous RAM so ``ttnn.from_torch`` never pins a >32 MiB ``MAP_PRIVATE`` mmap.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open

from tt_lerobot.megakernel.common import N_DRAM_BANKS, TILE
from . import config as C


def w_tiles(w_kn: torch.Tensor) -> torch.Tensor:
    """``[K, N]`` -> ``[Kt, Nt, 32, 32]``."""
    k, n = w_kn.shape
    assert k % TILE == 0 and n % TILE == 0, (k, n)
    return w_kn.reshape(k // TILE, TILE, n // TILE, TILE).permute(0, 2, 1, 3).contiguous()


def row_bcast_tiles(v: torch.Tensor) -> torch.Tensor:
    """``[N]`` -> ``[Nt, 32, 32]`` (every row of tile j equals ``v[32j:32j+32]``)."""
    n = v.numel()
    assert n % TILE == 0, n
    return v.reshape(n // TILE, 1, TILE).expand(-1, TILE, TILE).contiguous()


@dataclass
class PrefixLayerWeights:
    """Folded Nemotron-3 Dense VL Understanding pathway layer (``W`` stored as ``[K, N]`` bf16)."""

    w_qkv: torch.Tensor              # [2048, 4096] (input_layernorm folded; Q pre-scaled by 1/sqrt(128))
    k_norm_und_for_gen_w: torch.Tensor  # [128] fp32
    w_o: Optional[torch.Tensor]      # [2048, 2048] (None on layer 27)
    w_up: Optional[torch.Tensor]     # [2048, 9216] (post_attention_layernorm folded; None on layer 27)
    w_down: Optional[torch.Tensor]   # [9216, 2048] (None on layer 27)


@dataclass
class GenLayerWeights:
    """Folded Nemotron-3 Dense VL Generation pathway layer (``W`` stored as ``[K, N]`` bf16)."""

    w_qkv: torch.Tensor           # [2048, 4096] (input_layernorm_gen folded)
    q_norm_w_scaled: torch.Tensor  # [128] fp32 = q_norm_gen.weight * (1/sqrt(128))
    k_norm_w: torch.Tensor        # [128] fp32 = k_norm_gen.weight
    w_o: torch.Tensor             # [2048, 2048]
    w_up: torch.Tensor            # [2048, 9216] (post_attention_layernorm_gen folded)
    w_down: torch.Tensor          # [9216, 2048]


@dataclass
class Cosmos3EdgeFoldedWeights:
    """All active weights of Cosmos3-Edge loaded & algebraically folded in anonymous host RAM."""

    repo_id: str
    snapshot_dir: str
    config_json: Dict[str, Any]
    chunk_size: int
    n_action_steps: int
    original_action_dim: int
    domain_id: int
    fps: float
    view_description: str
    # Stage 1: Understanding Pathway (28L Nemotron-3)
    embed_tokens: torch.Tensor  # [131072, 2048] bf16
    prefix_layers: List[PrefixLayerWeights]
    # Stage 2: Generation Pathway (28L Nemotron-3 + I/O projections + Timestep MLP)
    gen_layers: List[GenLayerWeights]
    w_vae2llm: torch.Tensor          # [192, 2048] fp32
    b_vae2llm: torch.Tensor          # [2048] fp32
    w_llm2vae_folded: torch.Tensor   # [2048, 192] fp32 (norm_gen.weight folded!)
    b_llm2vae: torch.Tensor          # [192] fp32
    w_act2llm_masked: torch.Tensor   # [64, 2048] fp32 (domain_id=5, rows 10..63 zeroed)
    b_act2llm_plus_mod: torch.Tensor  # [2048] fp32 (bias + action_modality_embed)
    w_llm2act_folded: torch.Tensor   # [2048, 64] fp32 (norm_gen.weight folded, domain_id=5)
    b_llm2act: torch.Tensor          # [64] fp32
    # Timestep embedding MLP (kept in fp32 on host for exact precomputation of [num_steps, 2048])
    time_w1: torch.Tensor  # [2048, 256] fp32
    time_b1: torch.Tensor  # [2048] fp32
    time_w2: torch.Tensor  # [2048, 2048] fp32
    time_b2: torch.Tensor  # [2048] fp32
    # Action quantile unnormalizer stats
    action_q01: torch.Tensor  # [10] fp32
    action_q99: torch.Tensor  # [10] fp32
    # Frozen Wan2.2 VAE encoder state dict (86 tensors, ~299 MB bf16)
    vae_config: Dict[str, Any]
    vae_encoder_state_dict: Dict[str, torch.Tensor]

    def precompute_timestep_embeds(self, timesteps: Sequence[float]) -> torch.Tensor:
        """Exact fp32 ``TimestepEmbedding(SinusoidalTimesteps(t * 0.001))`` -> ``[N, 2048]`` bf16."""
        ts = torch.tensor(list(timesteps), dtype=torch.float32) * C.TIMESTEP_SCALE
        half = C.TIMESTEP_EMBED_DIM // 2
        freq = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
        ang = ts[:, None] * freq[None, :]
        sinus = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)  # [N, 256] fp32
        h = F.silu(F.linear(sinus, self.time_w1, self.time_b1))
        out = F.linear(h, self.time_w2, self.time_b2)
        return out.to(torch.bfloat16).contiguous()


def resolve_snapshot(repo_or_dir: str) -> str:
    p = Path(repo_or_dir)
    if p.is_dir() and (p / "model.safetensors").exists():
        return str(p)
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_or_dir)


def load_cosmos3_edge_weights(repo_or_dir: str = C.DEFAULT_DEMO_WEIGHTS_REPO) -> Cosmos3EdgeFoldedWeights:
    """Load, clone out of file mmap, and algebraically fold all active Cosmos3-Edge weights."""
    snap = resolve_snapshot(repo_or_dir)
    snap_path = Path(snap)
    cfg = json.loads((snap_path / "config.json").read_text())

    domain_id = int(cfg.get("domain_id", C.DOMAIN_ID))
    chunk_size = int(cfg.get("chunk_size", C.CHUNK_SIZE))
    n_action_steps = int(cfg.get("n_action_steps", C.N_ACTION_STEPS))
    act_shape = cfg.get("output_features", {}).get("action", {}).get("shape", [C.ORIGINAL_ACTION_DIM])
    orig_act_dim = int(act_shape[0])
    fps = float(cfg.get("fps", C.FPS))
    view_desc = str(cfg.get("view_description", C.DEFAULT_VIEW_DESCRIPTION))

    # Load quantile action unnormalization stats
    post_stat_path = snap_path / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    with safe_open(str(post_stat_path), framework="pt") as sf:
        action_q01 = sf.get_tensor("action.q01").float().clone()
        action_q99 = sf.get_tensor("action.q99").float().clone()

    with safe_open(os.path.join(snap, "model.safetensors"), framework="pt") as f:
        all_keys = list(f.keys())

        def get_f32(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.float32).clone()

        def get_bf16(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.bfloat16).clone()

        lm_p = "model.network.mot_backbone.model.language_model"
        embed_tokens = get_bf16(f"{lm_p}.embed_tokens.weight")  # [131072, 2048]

        # Stage 1: 28L Nemotron-3 Understanding Pathway
        prefix_layers: List[PrefixLayerWeights] = []
        for l in range(C.NUM_LAYERS):
            lp = f"{lm_p}.layers.{l}"
            g_in = get_f32(f"{lp}.input_layernorm.weight")  # [2048]
            wq = get_f32(f"{lp}.self_attn.q_proj.weight").t() * C.ATTN_SCALE  # [2048, 2048]
            wk = get_f32(f"{lp}.self_attn.k_proj.weight").t()  # [2048, 1024]
            wv = get_f32(f"{lp}.self_attn.v_proj.weight").t()  # [2048, 1024]
            w_qkv = (torch.cat([wq, wk, wv], dim=1) * g_in[:, None]).to(torch.bfloat16).contiguous()
            k_norm_u2g = get_f32(f"{lp}.self_attn.k_norm_und_for_gen.weight")  # [128]

            if l < C.NUM_LAYERS - 1:
                w_o = get_bf16(f"{lp}.self_attn.o_proj.weight").t().contiguous()
                g_post = get_f32(f"{lp}.post_attention_layernorm.weight")
                w_up = (get_f32(f"{lp}.mlp.up_proj.weight").t() * g_post[:, None]).to(torch.bfloat16).contiguous()
                w_down = get_bf16(f"{lp}.mlp.down_proj.weight").t().contiguous()
            else:
                w_o = w_up = w_down = None

            prefix_layers.append(
                PrefixLayerWeights(
                    w_qkv=w_qkv,
                    k_norm_und_for_gen_w=k_norm_u2g,
                    w_o=w_o,
                    w_up=w_up,
                    w_down=w_down,
                )
            )

        # Stage 2: 28L Nemotron-3 Generation Pathway
        gen_layers: List[GenLayerWeights] = []
        for l in range(C.NUM_LAYERS):
            lp = f"{lm_p}.layers.{l}"
            g_in = get_f32(f"{lp}.input_layernorm_gen.weight")
            wq = get_f32(f"{lp}.self_attn.q_proj_gen.weight").t()
            wk = get_f32(f"{lp}.self_attn.k_proj_gen.weight").t()
            wv = get_f32(f"{lp}.self_attn.v_proj_gen.weight").t()
            w_qkv = (torch.cat([wq, wk, wv], dim=1) * g_in[:, None]).to(torch.bfloat16).contiguous()
            q_norm_s = get_f32(f"{lp}.self_attn.q_norm_gen.weight") * C.ATTN_SCALE
            k_norm = get_f32(f"{lp}.self_attn.k_norm_gen.weight")
            w_o = get_bf16(f"{lp}.self_attn.o_proj_gen.weight").t().contiguous()
            g_post = get_f32(f"{lp}.post_attention_layernorm_gen.weight")
            w_up = (get_f32(f"{lp}.mlp_gen.up_proj.weight").t() * g_post[:, None]).to(torch.bfloat16).contiguous()
            w_down = get_bf16(f"{lp}.mlp_gen.down_proj.weight").t().contiguous()

            gen_layers.append(
                GenLayerWeights(
                    w_qkv=w_qkv,
                    q_norm_w_scaled=q_norm_s,
                    k_norm_w=k_norm,
                    w_o=w_o,
                    w_up=w_up,
                    w_down=w_down,
                )
            )

        # Final generation RMSNorm + I/O projections
        norm_gen_w = get_f32(f"{lm_p}.norm_gen.weight")  # [2048]
        w_vae2llm = get_f32("model.network.vae2llm.weight").t().contiguous()  # [192, 2048]
        b_vae2llm = get_f32("model.network.vae2llm.bias")  # [2048]
        w_llm2vae_folded = (get_f32("model.network.llm2vae.weight").t() * norm_gen_w[:, None]).contiguous()  # [2048, 192]
        b_llm2vae = get_f32("model.network.llm2vae.bias")  # [192]

        # DomainAwareLinear stores [num_domains, input_size * output_size] in [input_size, output_size] order!
        act2llm_fc = get_f32("model.network.action2llm.fc.weight")[domain_id].reshape(C.MAX_ACTION_DIM, C.HIDDEN_SIZE)
        w_act2llm_masked = act2llm_fc.clone()
        w_act2llm_masked[orig_act_dim:, :] = 0.0
        b_act2llm = get_f32("model.network.action2llm.bias.weight")[domain_id]  # [2048]
        mod_emb = get_f32("model.network.action_modality_embed.weight")  # [2048]
        b_act2llm_plus_mod = (b_act2llm + mod_emb).contiguous()

        llm2act_fc = get_f32("model.network.llm2action.fc.weight")[domain_id].reshape(C.HIDDEN_SIZE, C.MAX_ACTION_DIM)
        w_llm2act_folded = (llm2act_fc * norm_gen_w[:, None]).contiguous()  # [2048, 64]
        b_llm2act = get_f32("model.network.llm2action.bias.weight")[domain_id]  # [64]

        # Timestep embedder (fp32)
        time_w1 = get_f32("model.network.time_embedder.linear_1.weight")
        time_b1 = get_f32("model.network.time_embedder.linear_1.bias")
        time_w2 = get_f32("model.network.time_embedder.linear_2.weight")
        time_b2 = get_f32("model.network.time_embedder.linear_2.bias")

        # Frozen Wan2.2 VAE encoder weights (~299 MB bf16, cloned out of mmap!)
        vae_enc_sd: Dict[str, torch.Tensor] = {}
        vae_prefix = "model.network.vae."
        for k in all_keys:
            if k.startswith("model.network.vae.encoder.") or k.startswith("model.network.vae.quant_conv."):
                vae_enc_sd[k[len(vae_prefix) :]] = get_bf16(k)

    return Cosmos3EdgeFoldedWeights(
        repo_id=repo_or_dir,
        snapshot_dir=snap,
        config_json=cfg,
        chunk_size=chunk_size,
        n_action_steps=n_action_steps,
        original_action_dim=orig_act_dim,
        domain_id=domain_id,
        fps=fps,
        view_description=view_desc,
        embed_tokens=embed_tokens,
        prefix_layers=prefix_layers,
        gen_layers=gen_layers,
        w_vae2llm=w_vae2llm,
        b_vae2llm=b_vae2llm,
        w_llm2vae_folded=w_llm2vae_folded,
        b_llm2vae=b_llm2vae,
        w_act2llm_masked=w_act2llm_masked,
        b_act2llm_plus_mod=b_act2llm_plus_mod,
        w_llm2act_folded=w_llm2act_folded,
        b_llm2act=b_llm2act,
        time_w1=time_w1,
        time_b1=time_b1,
        time_w2=time_w2,
        time_b2=time_b2,
        action_q01=action_q01,
        action_q99=action_q99,
        vae_config=cfg["vae"],
        vae_encoder_state_dict=vae_enc_sd,
    )


def build_wan_vae_encoder(weights: Cosmos3EdgeFoldedWeights):
    """Instantiate frozen Wan2.2 VAE encoder + quant_conv on CPU bf16 (no decoder weights!)."""
    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan.from_config(weights.vae_config).to(torch.bfloat16).eval()
    # Drop unused 1.11 GB decoder immediately to save host RAM!
    vae.decoder = None
    vae.post_quant_conv = None
    missing, unexpected = vae.load_state_dict(weights.vae_encoder_state_dict, strict=False)
    real_missing = [k for k in missing if not k.startswith(("decoder.", "post_quant_conv."))]
    if real_missing or unexpected:
        raise RuntimeError(f"VAE encoder load mismatch: missing={real_missing}, unexpected={unexpected}")
    vae.requires_grad_(False)
    return vae


def pack_pair_striped_arena(
    ops_spec: Sequence[Tuple[torch.Tensor, int, int] | Tuple[torch.Tensor, int, int, int]],
) -> torch.Tensor:
    """Pack a sequence of ``(w_kn [K, N], n_groups, piece[, ct=2])`` ops into an 8-bank striped ``[8, T_per_bank, 32, 32]`` bf16 arena.

    Global page ``g = p * nq + q`` (``p in 0..n_groups-1``, ``q in 0..nq-1``) holds ``ct * piece`` tiles:
    for ``k in 0..piece-1``, ``[W(q*piece+k, ct*p + 0), ..., W(q*piece+k, ct*p + ct - 1)]``.
    Bank striping: page ``g`` -> bank ``g % 8``, slot ``g // 8`` within the op's bank-aligned region.
    """
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    for spec in ops_spec:
        if len(spec) == 3:
            w_kn, ng, piece = spec
            ct = 2
        else:
            w_kn, ng, piece, ct = spec
        wt = w_tiles(w_kn.to(torch.bfloat16))  # [Kt, Nt, 32, 32]
        kt, nt = wt.shape[0], wt.shape[1]
        assert kt % piece == 0 and nt == ct * ng, (kt, nt, ng, piece, ct)
        nq = kt // piece
        total_pages = ng * nq
        pages_per_bank = (total_pages + N_DRAM_BANKS - 1) // N_DRAM_BANKS
        pt = ct * piece
        region = torch.zeros(N_DRAM_BANKS, pages_per_bank, pt, TILE, TILE, dtype=torch.bfloat16)
        for p in range(ng):
            c0 = ct * p
            for q in range(nq):
                g = p * nq + q
                b = g % N_DRAM_BANKS
                s = g // N_DRAM_BANKS
                k0 = q * piece
                k1 = k0 + piece
                for t in range(ct):
                    region[b, s, t::ct] = wt[k0:k1, c0 + t]
        for b in range(N_DRAM_BANKS):
            bank_chunks[b].append(region[b].reshape(-1, TILE, TILE))
    return torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)


def make_base_constants_tensor(device):
    """Upload resident bf16 constant tiles ``[ONES, IDENT, ZERO]`` to DRAM."""
    import ttnn

    ones = torch.ones(TILE, TILE, dtype=torch.bfloat16)
    ident = torch.eye(TILE, dtype=torch.bfloat16)
    zero = torch.zeros(TILE, TILE, dtype=torch.bfloat16)
    c = torch.cat([ones, ident, zero], dim=1).contiguous()
    return ttnn.from_torch(c, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
