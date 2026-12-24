"""Cosmos3-Nano streaming weight loader, algebraic folding, 8-bank Blackhole bfp8 packer, & Wan2.2 VAE encoder.

Streaming architecture for 32.94 GB checkpoints:
  - Small weights (time_embedder, I/O projections, quantile stats, frozen Wan2.2 VAE encoder) are loaded once.
  - All 36 Understanding layers + 36 Generation layers (~13.6 GiB in bfp8) are streamed **layer-by-layer**
    from ``model.safetensors``, cloned out of the file mmap into anonymous RAM (Linux 7.0 + TT-KMD 2.9.0
    guardrail against >32 MiB ``MAP_PRIVATE`` RO-pin livelock), algebraically norm-folded, packed into
    8-bank ``[8, T_per_bank, 32, 32]`` arenas, uploaded directly to Blackhole ``bfloat8_b`` DRAM, and freed
    immediately so peak host RAM stays low (~1.5 GB instead of >30 GB!).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open

from tt_lerobot.megakernel.common import N_DRAM_BANKS, TILE
from . import config as C

LM_PREFIX = "model.network.mot_backbone.model.language_model"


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


def interleave_swiglu_cols(w_up_kn: torch.Tensor, w_gate_kn: torch.Tensor) -> torch.Tensor:
    """Interleave ``[K, I]`` up & gate weights by 32-col tiles into ``[K, 2*I]`` -> ``[up_0, gate_0, up_1, gate_1, ...]``.

    With ``ct = 4``, quad ``p`` holds ``[up_{2p}, gate_{2p}, up_{2p+1}, gate_{2p+1}]`` so TRISC computes
    two SwiGLU output tiles per quad with 2x fewer ``in0`` unpacks.
    """
    k, i_dim = w_up_kn.shape
    assert w_gate_kn.shape == (k, i_dim) and k % TILE == 0 and i_dim % TILE == 0
    it = i_dim // TILE
    u = w_up_kn.reshape(k, it, TILE)
    g = w_gate_kn.reshape(k, it, TILE)
    return torch.stack([u, g], dim=2).reshape(k, 2 * i_dim).contiguous()


@dataclass
class PrefixLayerWeights:
    """Folded Qwen3-VL Understanding pathway layer (``W`` stored as ``[K, N]`` bf16)."""

    w_qkv: torch.Tensor              # [4096, 6144] (input_layernorm folded; QK norm runs in kernel)
    q_norm_w_scaled: torch.Tensor    # [128] fp32 = q_norm.weight * (1/sqrt(128))
    k_norm_w: torch.Tensor           # [128] fp32 = k_norm.weight
    w_o: Optional[torch.Tensor]      # [4096, 4096] (None on layer 35)
    w_gu: Optional[torch.Tensor]     # [4096, 24576] interleaved [up_i, gate_i] (post_attn_ln folded; None on 35)
    w_down: Optional[torch.Tensor]   # [12288, 4096] (None on layer 35)


@dataclass
class GenLayerWeights:
    """Folded Qwen3-VL Generation pathway layer (``W`` stored as ``[K, N]`` bf16)."""

    w_qkv: torch.Tensor              # [4096, 6144] (input_layernorm_gen folded)
    q_norm_w_scaled: torch.Tensor    # [128] fp32 = q_norm_gen.weight * (1/sqrt(128))
    k_norm_w: torch.Tensor           # [128] fp32 = k_norm_gen.weight
    w_o: torch.Tensor                # [4096, 4096]
    w_gu: torch.Tensor               # [4096, 24576] interleaved [up_i, gate_i] (post_attn_ln_gen folded)
    w_down: torch.Tensor             # [12288, 4096]


@dataclass
class Cosmos3NanoWeightsHandle:
    """Lightweight handle for Cosmos3-Nano: holds small host tensors & streams 72 MoT layers from safetensors."""

    repo_id: str
    snapshot_dir: str
    safetensors_path: str
    config_json: Dict[str, Any]
    chunk_size: int
    n_action_steps: int
    original_action_dim: int
    domain_id: int
    fps: float
    view_description: str
    # Small Generation I/O projections (already norm_gen folded)
    w_vae2llm: torch.Tensor          # [192, 4096] fp32
    b_vae2llm: torch.Tensor          # [4096] fp32
    w_llm2vae_folded: torch.Tensor   # [4096, 192] fp32 (norm_gen.weight folded)
    b_llm2vae: torch.Tensor          # [192] fp32
    w_act2llm_masked: torch.Tensor   # [64, 4096] fp32 (domain_id=5, rows 10..63 zeroed)
    b_act2llm_plus_mod: torch.Tensor  # [4096] fp32 (bias + action_modality_embed)
    w_llm2act_folded: torch.Tensor   # [4096, 64] fp32 (norm_gen.weight folded, domain_id=5)
    b_llm2act: torch.Tensor          # [64] fp32
    # Timestep embedding MLP (kept in fp32 on host for exact precomputation of [num_steps, 4096])
    time_w1: torch.Tensor  # [4096, 256] fp32
    time_b1: torch.Tensor  # [4096] fp32
    time_w2: torch.Tensor  # [4096, 4096] fp32
    time_b2: torch.Tensor  # [4096] fp32
    # Action quantile unnormalizer stats
    action_q01: torch.Tensor  # [10] fp32
    action_q99: torch.Tensor  # [10] fp32
    # Frozen Wan2.2 VAE encoder state dict (~299 MB bf16)
    vae_config: Dict[str, Any]
    vae_encoder_state_dict: Dict[str, torch.Tensor]

    def load_embed_tokens_bf16(self) -> torch.Tensor:
        """Load ``embed_tokens`` ``[151936, 4096]`` bf16 cloned out of safetensors mmap."""
        with safe_open(self.safetensors_path, framework="pt") as f:
            return f.get_tensor(f"{LM_PREFIX}.embed_tokens.weight").to(torch.bfloat16).clone().contiguous()

    def iter_prefix_layers(self) -> Iterator[Tuple[int, PrefixLayerWeights]]:
        """Stream and fold Understanding layers ``0..35`` one layer at a time to keep host RAM minimal."""
        with safe_open(self.safetensors_path, framework="pt") as f:
            def get_f32(k: str) -> torch.Tensor:
                return f.get_tensor(k).to(torch.float32).clone()

            def get_bf16(k: str) -> torch.Tensor:
                return f.get_tensor(k).to(torch.bfloat16).clone()

            for l in range(C.NUM_LAYERS):
                lp = f"{LM_PREFIX}.layers.{l}"
                g_in = get_f32(f"{lp}.input_layernorm.weight")  # [4096]
                wq = get_f32(f"{lp}.self_attn.q_proj.weight").t()  # [4096, 4096]
                wk = get_f32(f"{lp}.self_attn.k_proj.weight").t()  # [4096, 1024]
                wv = get_f32(f"{lp}.self_attn.v_proj.weight").t()  # [4096, 1024]
                w_qkv = (torch.cat([wq, wk, wv], dim=1) * g_in[:, None]).to(torch.bfloat16).contiguous()
                del wq, wk, wv, g_in

                q_norm_s = (get_f32(f"{lp}.self_attn.q_norm.weight") * C.ATTN_SCALE).contiguous()
                k_norm = get_f32(f"{lp}.self_attn.k_norm.weight").contiguous()

                if l < C.NUM_LAYERS - 1:
                    w_o = get_bf16(f"{lp}.self_attn.o_proj.weight").t().contiguous()
                    g_post = get_f32(f"{lp}.post_attention_layernorm.weight")
                    w_up = (get_f32(f"{lp}.mlp.up_proj.weight").t() * g_post[:, None]).to(torch.bfloat16)
                    w_gate = (get_f32(f"{lp}.mlp.gate_proj.weight").t() * g_post[:, None]).to(torch.bfloat16)
                    w_gu = interleave_swiglu_cols(w_up, w_gate)
                    del w_up, w_gate, g_post
                    w_down = get_bf16(f"{lp}.mlp.down_proj.weight").t().contiguous()
                else:
                    w_o = w_gu = w_down = None

                yield l, PrefixLayerWeights(
                    w_qkv=w_qkv,
                    q_norm_w_scaled=q_norm_s,
                    k_norm_w=k_norm,
                    w_o=w_o,
                    w_gu=w_gu,
                    w_down=w_down,
                )

    def iter_gen_layers(self) -> Iterator[Tuple[int, GenLayerWeights]]:
        """Stream and fold Generation layers ``0..35`` one layer at a time to keep host RAM minimal."""
        with safe_open(self.safetensors_path, framework="pt") as f:
            def get_f32(k: str) -> torch.Tensor:
                return f.get_tensor(k).to(torch.float32).clone()

            def get_bf16(k: str) -> torch.Tensor:
                return f.get_tensor(k).to(torch.bfloat16).clone()

            for l in range(C.NUM_LAYERS):
                lp = f"{LM_PREFIX}.layers.{l}"
                g_in = get_f32(f"{lp}.input_layernorm_gen.weight")
                wq = get_f32(f"{lp}.self_attn.q_proj_gen.weight").t()
                wk = get_f32(f"{lp}.self_attn.k_proj_gen.weight").t()
                wv = get_f32(f"{lp}.self_attn.v_proj_gen.weight").t()
                w_qkv = (torch.cat([wq, wk, wv], dim=1) * g_in[:, None]).to(torch.bfloat16).contiguous()
                del wq, wk, wv, g_in

                q_norm_s = (get_f32(f"{lp}.self_attn.q_norm_gen.weight") * C.ATTN_SCALE).contiguous()
                k_norm = get_f32(f"{lp}.self_attn.k_norm_gen.weight").contiguous()
                w_o = get_bf16(f"{lp}.self_attn.o_proj_gen.weight").t().contiguous()
                g_post = get_f32(f"{lp}.post_attention_layernorm_gen.weight")
                w_up = (get_f32(f"{lp}.mlp_gen.up_proj.weight").t() * g_post[:, None]).to(torch.bfloat16)
                w_gate = (get_f32(f"{lp}.mlp_gen.gate_proj.weight").t() * g_post[:, None]).to(torch.bfloat16)
                w_gu = interleave_swiglu_cols(w_up, w_gate)
                del w_up, w_gate, g_post
                w_down = get_bf16(f"{lp}.mlp_gen.down_proj.weight").t().contiguous()

                yield l, GenLayerWeights(
                    w_qkv=w_qkv,
                    q_norm_w_scaled=q_norm_s,
                    k_norm_w=k_norm,
                    w_o=w_o,
                    w_gu=w_gu,
                    w_down=w_down,
                )

    def precompute_timestep_embeds(self, timesteps: Sequence[float]) -> torch.Tensor:
        """Exact fp32 ``TimestepEmbedding(SinusoidalTimesteps(t * 0.001))`` -> ``[N, 4096]`` bf16."""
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

    try:
        snap = snapshot_download(repo_or_dir, local_files_only=True)
        if (Path(snap) / "model.safetensors").exists():
            return snap
    except Exception:
        pass
    return snapshot_download(repo_or_dir)


def load_cosmos3_nano_weights(repo_or_dir: str = C.DEFAULT_DEMO_WEIGHTS_REPO) -> Cosmos3NanoWeightsHandle:
    """Open Cosmos3-Nano snapshot & load small host weights + Wan2.2 VAE encoder (72 MoT layers stream on upload)."""
    snap = resolve_snapshot(repo_or_dir)
    snap_path = Path(snap)
    st_path = os.path.join(snap, "model.safetensors")
    cfg = json.loads((snap_path / "config.json").read_text())

    domain_id = int(cfg.get("domain_id", C.DOMAIN_ID))
    chunk_size = int(cfg.get("chunk_size", C.CHUNK_SIZE))
    n_action_steps = int(cfg.get("n_action_steps", C.N_ACTION_STEPS))
    act_shape = cfg.get("output_features", {}).get("action", {}).get("shape", [C.ORIGINAL_ACTION_DIM])
    orig_act_dim = int(act_shape[0])
    fps = float(cfg.get("fps", C.FPS))
    view_desc = str(cfg.get("view_description", C.DEFAULT_VIEW_DESCRIPTION))

    post_stat_path = snap_path / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    with safe_open(str(post_stat_path), framework="pt") as sf:
        action_q01 = sf.get_tensor("action.q01").float().clone()
        action_q99 = sf.get_tensor("action.q99").float().clone()

    with safe_open(st_path, framework="pt") as f:
        all_keys = list(f.keys())

        def get_f32(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.float32).clone()

        def get_bf16(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.bfloat16).clone()

        norm_gen_w = get_f32(f"{LM_PREFIX}.norm_gen.weight")  # [4096]
        w_vae2llm = get_f32("model.network.vae2llm.weight").t().contiguous()  # [192, 4096]
        b_vae2llm = get_f32("model.network.vae2llm.bias")  # [4096]
        w_llm2vae_folded = (get_f32("model.network.llm2vae.weight").t() * norm_gen_w[:, None]).contiguous()
        b_llm2vae = get_f32("model.network.llm2vae.bias")  # [192]

        # DomainAwareLinear stores [num_domains, input_size * output_size] in [input_size, output_size] order
        act2llm_fc = get_f32("model.network.action2llm.fc.weight")[domain_id].reshape(C.MAX_ACTION_DIM, C.HIDDEN_SIZE)
        w_act2llm_masked = act2llm_fc.clone()
        w_act2llm_masked[orig_act_dim:, :] = 0.0
        b_act2llm = get_f32("model.network.action2llm.bias.weight")[domain_id]  # [4096]
        mod_emb = get_f32("model.network.action_modality_embed.weight")  # [4096]
        b_act2llm_plus_mod = (b_act2llm + mod_emb).contiguous()

        llm2act_fc = get_f32("model.network.llm2action.fc.weight")[domain_id].reshape(C.HIDDEN_SIZE, C.MAX_ACTION_DIM)
        w_llm2act_folded = (llm2act_fc * norm_gen_w[:, None]).contiguous()  # [4096, 64]
        b_llm2act = get_f32("model.network.llm2action.bias.weight")[domain_id]  # [64]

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

    return Cosmos3NanoWeightsHandle(
        repo_id=repo_or_dir,
        snapshot_dir=snap,
        safetensors_path=st_path,
        config_json=cfg,
        chunk_size=chunk_size,
        n_action_steps=n_action_steps,
        original_action_dim=orig_act_dim,
        domain_id=domain_id,
        fps=fps,
        view_description=view_desc,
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


def build_wan_vae_encoder(weights: Cosmos3NanoWeightsHandle):
    """Instantiate frozen Wan2.2 VAE encoder + quant_conv on CPU bf16 (drops unused 1.11 GB decoder!)."""
    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan.from_config(weights.vae_config).to(torch.bfloat16).eval()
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
    Vectorized across all ``(p, q)`` for fast streaming of 72 Qwen3-VL layers!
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

        # Vectorized page assembly: [Kt, Nt, 32, 32] -> [ng, nq, piece, ct, 32, 32] -> [total_pages, pt, 32, 32]
        pages = (
            wt.reshape(nq, piece, ng, ct, TILE, TILE)
            .permute(2, 0, 1, 3, 4, 5)
            .contiguous()
            .reshape(total_pages, pt, TILE, TILE)
        )
        pad_pages = pages_per_bank * N_DRAM_BANKS - total_pages
        if pad_pages > 0:
            pages = torch.cat(
                [pages, torch.zeros(pad_pages, pt, TILE, TILE, dtype=torch.bfloat16)], dim=0
            )
        # [pages_per_bank, 8, pt, 32, 32] -> [8, pages_per_bank * pt, 32, 32]
        region = pages.reshape(pages_per_bank, N_DRAM_BANKS, pt, TILE, TILE).permute(1, 0, 2, 3, 4).contiguous()
        for b in range(N_DRAM_BANKS):
            bank_chunks[b].append(region[b].reshape(-1, TILE, TILE))
    return torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)


def discover_dram_halves(device=None, ncol: int = 11) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
    """Dynamically discover `(east_x, west_banks[4], east_banks[4])` from Blackhole NOC_0 topology."""
    if device is None:
        return 6, (0, 1, 2, 3), (4, 5, 6, 7)
    import ttnn

    opt0 = [(int(c.x), int(c.y)) for c in device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)]
    west_banks = tuple(b for b, (cx, _) in enumerate(opt0) if cx == 0)
    east_banks = tuple(b for b, (cx, _) in enumerate(opt0) if cx > 0)
    assert len(west_banks) == 4 and len(east_banks) == 4, opt0
    east_x = opt0[east_banks[0]][0]
    assert 1 <= east_x < ncol, f"Unexpected east_x={east_x} for ncol={ncol}"
    return int(east_x), west_banks, east_banks


def split_we(total: int, x: int, ncol: int, east_x: int) -> Tuple[int, int]:
    """50/50 West/East column split of `total` (even) groups -> `(p0_x, np_x)`."""
    assert total % 2 == 0, total
    half = total // 2
    if x < east_x:
        nw = east_x
        lx = x
        np_x = half // nw + (1 if lx < (half % nw) else 0)
        p0_x = lx * (half // nw) + min(lx, half % nw)
        return p0_x, np_x
    ne = ncol - east_x
    lx = x - east_x
    np_x = half // ne + (1 if lx < (half % ne) else 0)
    p0_x = half + lx * (half // ne) + min(lx, half % ne)
    return p0_x, np_x


def build_qkv_we_order(ncol: int = 11, east_x: int = 6) -> Tuple[List[int], List[int]]:
    """Build 48-quad QKV order (0..31=Q, 32..39=K, 40..47=V) under 50/50 West/East split.

    Guarantees EVERY K (32..39) and V (40..47) quad sits on a column `x != target_kv_head_g` (0..7)
    so vertical multicasts down column `g` have zero self-loopback!
    Returns `(order_48, per_col_packed_u32)`.
    """
    col_quads: List[List[int]] = [[] for _ in range(ncol)]
    col_caps = [split_we(48, x, ncol, east_x)[1] for x in range(ncol)]
    # Place K0..K7 and V0..V7 on the highest columns (x = ncol-1 down to 7), avoiding x == g!
    # For ncol=11, east_x=6: caps = [4,4,4,4,4,4, 5,5,5,5,4]
    #   x=10 (4): K4..K7; x=9 (5): K0..K3 + Q; x=8 (5): V4..V7 + Q; x=7 (5): V0..V3 + Q; x=0..6: Q!
    # For ncol=11, east_x=5: caps = [5,5,5,5,4, 4,4,4,4,4,4]
    #   x=10 (4): K4..K7; x=9 (4): K0..K3; x=8 (4): V4..V7; x=7 (4): V0..V3; x=0..6: Q!
    # For ncol=12: caps = 4 each -> x=11: K4..K7; x=10: K0..K3; x=9: V4..V7; x=8: V0..V3; x=0..7: Q!
    kv_groups = [
        (ncol - 1, [36, 37, 38, 39]),  # K4..K7
        (ncol - 2, [32, 33, 34, 35]),  # K0..K3
        (ncol - 3, [44, 45, 46, 47]),  # V4..V7
        (ncol - 4, [40, 41, 42, 43]),  # V0..V3
    ]
    for cx, heads in kv_groups:
        for h in heads:
            g = (h - 32) if h < 40 else (h - 40)
            assert cx != g, f"Self-loopback on col {cx} for kv head {g}"
        col_quads[cx].extend(heads)

    q_next = 0
    for x in range(ncol):
        rem = col_caps[x] - len(col_quads[x])
        assert rem >= 0, (x, col_caps[x], col_quads[x])
        if rem > 0:
            # Put Q heads BEFORE K/V on that column so matmuls start immediately
            col_quads[x] = list(range(q_next, q_next + rem)) + col_quads[x]
            q_next += rem
    assert q_next == 32, q_next

    order: List[int] = []
    packed: List[int] = []
    for x in range(ncol):
        order.extend(col_quads[x])
        word = 0
        for s, code in enumerate(col_quads[x]):
            word |= (int(code) & 63) << (6 * s)
        packed.append(word)
    assert len(order) == 48 and len(set(order)) == 48
    return order, packed


def permute_qkv_balanced_quads(w_qkv_kn: torch.Tensor, ncol: int = 11, east_x: int = 6) -> torch.Tensor:
    """Reorder QKV `[K, 6144]` (48 heads x 128 cols) to match `build_qkv_we_order(ncol, east_x)`."""
    k, n = w_qkv_kn.shape
    assert n == C.NQKV_T * TILE, (k, n)
    order, _ = build_qkv_we_order(ncol=ncol, east_x=east_x)
    heads = w_qkv_kn.reshape(k, 48, C.HEAD_DIM)
    return heads[:, order, :].reshape(k, n).contiguous()


def pack_we_banklocal_8bank_arena(
    ops_spec: Sequence[Tuple[torch.Tensor, int, int, int]],
    *,
    ncol: int = 11,
    east_x: int = 6,
    west_banks: Tuple[int, ...] = (0, 1, 2, 3),
    east_banks: Tuple[int, ...] = (4, 5, 6, 7),
) -> torch.Tensor:
    """Pack `(w_kn [K, N], n_groups, piece, ct)` ops into 50/50 West/East bank-local `[8, T_per_bank, 32, 32]` arena.

    West cols `0..east_x-1` read ONLY `west_banks[4]`; East cols `east_x..ncol-1` read ONLY `east_banks[4]`.
    Zero cross-half NoC traffic (~414 GB/s sustained!) and ZERO padding waste!
    """
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    for w_kn, ng, piece, ct in ops_spec:
        wt = w_tiles(w_kn.to(torch.bfloat16))  # [Kt, Nt, 32, 32]
        kt, nt = wt.shape[0], wt.shape[1]
        assert kt % piece == 0 and nt == ct * ng and ng % 2 == 0, (kt, nt, ng, piece, ct)
        nq = kt // piece
        assert nq % 4 == 0, f"nq={nq} must be a multiple of 4 for zero-waste 4-bank half packing"
        pt = ct * piece
        half = ng // 2
        slots_per_group = nq // 4
        total_slots_per_bank = half * slots_per_group

        pages = (
            wt.reshape(nq, piece, ng, ct, TILE, TILE)
            .permute(2, 0, 1, 3, 4, 5)
            .contiguous()
            .reshape(ng, nq, pt, TILE, TILE)
        )
        region = torch.empty(N_DRAM_BANKS, total_slots_per_bank, pt, TILE, TILE, dtype=torch.bfloat16)
        for x in range(ncol):
            p0_x, np_x = split_we(ng, x, ncol, east_x)
            if np_x == 0:
                continue
            is_west = x < east_x
            lx = x if is_west else (x - east_x)
            banks4 = west_banks if is_west else east_banks
            local_p0 = p0_x if is_west else (p0_x - half)
            col_pages = pages[p0_x : p0_x + np_x].reshape(np_x * slots_per_group, 4, pt, TILE, TILE)
            s0 = local_p0 * slots_per_group
            s1 = s0 + np_x * slots_per_group
            # Page j of col x -> bank = banks4[(lx + j) & 3], slot = s0 + (j >> 2)
            # So banks4[bi] receives k = (bi - lx) & 3!
            for bi in range(4):
                k = (bi - lx) & 3
                region[banks4[bi], s0:s1] = col_pages[:, k]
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
    return ttnn.from_torch(
        c, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
