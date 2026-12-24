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


def col_split_n(total: int, ncol: int, x: int) -> int:
    return total // ncol + (1 if x < (total % ncol) else 0)


def col_split_0(total: int, ncol: int, x: int) -> int:
    rem = total % ncol
    return x * (total // ncol) + (x if x < rem else rem)


def pack_col_staggered_arena(
    ops_spec: Sequence[Tuple[torch.Tensor, int, int, bool]],
    ncol: int,
) -> torch.Tensor:
    """Pack ``(w_kn [K, N], piece, ct_or_0, single_pass)`` ops into an 8-bank column-staggered ``(x+j)&7`` arena.

    Two modes:
      - ``single_pass=False`` (e.g. QKV ``N=128, ct=4``; UP ``N=288, ct=4``):
        ``ng = Nt // ct`` column-blocks split across ``ncol`` via ``col_split_0/col_split_n``.
        Each page has ``slot_tiles = ct * piece`` tiles.
      - ``single_pass=True`` (e.g. O/DOWN ``N=64``):
        ``np = 1`` per column! Column ``x`` gets ``ct_x = col_split_n(Nt, ncol, x)`` tiles
        (for ``Nt=64, ncol=11``: cols ``0..9`` get ``6``, col ``10`` gets ``4``; for ``ncol=12``: ``6``/``5``).
        All banks use uniform slot size ``slot_tiles = max_ct * piece`` (col ``x`` packs ``ct_x * piece``
        tiles at the start of its slot and only reads ``ct_x * piece`` tiles -> zero wasted DRAM BW!).

    Bank striping: page ``j`` (``0 .. np_x * nq - 1``) of column ``x`` goes to bank ``(x + j) & 7``!
    """
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    for w_kn, piece, ct_arg, single_pass in ops_spec:
        wt = w_tiles(w_kn.to(torch.bfloat16))  # [Kt, Nt, 32, 32]
        kt, nt = wt.shape[0], wt.shape[1]
        assert kt % piece == 0, (kt, piece)
        nq = kt // piece
        if single_pass:
            max_ct = col_split_n(nt, ncol, 0)
            col_meta = [(col_split_0(nt, ncol, cx), col_split_n(nt, ncol, cx), 1) for cx in range(ncol)]
        else:
            assert nt % ct_arg == 0, (nt, ct_arg)
            ng = nt // ct_arg
            max_ct = ct_arg
            col_meta = [
                (col_split_0(ng, ncol, cx) * ct_arg, ct_arg, col_split_n(ng, ncol, cx))
                for cx in range(ncol)
            ]

        slot_tiles = max_ct * piece
        b_counts = [0] * N_DRAM_BANKS
        for cx in range(ncol):
            pages_cx = col_meta[cx][2] * nq
            for j in range(pages_cx):
                b_counts[(cx + j) & 7] += 1
        slots_per_bank = max(b_counts)
        region = torch.zeros(N_DRAM_BANKS, slots_per_bank, slot_tiles, TILE, TILE, dtype=torch.bfloat16)

        b_cur = [0] * N_DRAM_BANKS
        for cx in range(ncol):
            c0, ct_x, np_cx = col_meta[cx]
            j = 0
            for s in range(np_cx):
                cs = c0 + s * ct_x
                for q in range(nq):
                    b = (cx + j) & 7
                    sl = b_cur[b]
                    b_cur[b] += 1
                    k0 = q * piece
                    k1 = k0 + piece
                    region[b, sl, : ct_x * piece] = wt[k0:k1, cs : cs + ct_x].reshape(ct_x * piece, TILE, TILE)
                    j += 1

        for b in range(N_DRAM_BANKS):
            bank_chunks[b].append(region[b].reshape(-1, TILE, TILE))
    return torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)


def discover_dram_halves(device=None, ncol: int = 11) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
    """Dynamically discover ``(east_x, west_banks[4], east_banks[4])`` from Blackhole NOC_0 topology."""
    if device is None:
        return 7, (0, 1, 2, 3), (4, 5, 6, 7)
    import ttnn

    opt0 = [(int(c.x), int(c.y)) for c in device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)]
    west_banks = tuple(b for b, (cx, _) in enumerate(opt0) if cx == 0)
    east_banks = tuple(b for b, (cx, _) in enumerate(opt0) if cx > 0)
    assert len(west_banks) == 4 and len(east_banks) == 4, opt0
    east_x = opt0[east_banks[0]][0]
    assert 1 <= east_x < ncol, f"Unexpected east_x={east_x} for ncol={ncol}"
    return int(east_x), west_banks, east_banks


def west_groups(total: int, ncol: int, east_x: int) -> int:
    """Proportional West-half group count so every column has uniform max load (e.g. 17/15 for 32, 39/33 for 72)."""
    return (total * east_x + (ncol >> 1)) // ncol


def split_we(total: int, x: int, ncol: int, east_x: int) -> Tuple[int, int]:
    """Proportional West/East column split of ``total`` groups -> ``(p0_x, np_x)``."""
    w_tot = west_groups(total, ncol, east_x)
    if x < east_x:
        nw = east_x
        lx = x
        np_x = w_tot // nw + (1 if lx < (w_tot % nw) else 0)
        p0_x = lx * (w_tot // nw) + min(lx, w_tot % nw)
        return p0_x, np_x
    e_tot = total - w_tot
    ne = ncol - east_x
    lx = x - east_x
    np_x = e_tot // ne + (1 if lx < (e_tot % ne) else 0)
    p0_x = w_tot + lx * (e_tot // ne) + min(lx, e_tot % ne)
    return p0_x, np_x


def build_qkv_we_order(ncol: int = 11, east_x: int = 7) -> Tuple[List[int], List[int]]:
    """Build 32-quad QKV order (``0..15=Q``, ``16..23=K``, ``24..31=V``) under proportional West/East split.

    Guarantees:
      1. EVERY K (``16..23``) and V (``24..31``) quad sits on a column ``x != target_kv_head_g`` (``0..7``)
         so vertical transfers down column ``g`` have ZERO self-loopback.
      2. At most ONE K head and ONE V head per column (eliminates 3-K-head TRISC/DRAM stragglers!).
    Returns ``(order_32, per_col_packed_u32)`` (5 x 6-bit head codes per column).
    """
    col_caps = [split_we(32, x, ncol, east_x)[1] for x in range(ncol)]
    col_quads: List[List[int]] = [[] for _ in range(ncol)]

    # 1. Spread 8 K heads (16..23) 1-per-column (max 1 K head/col, cx != g)
    has_k = [False] * ncol
    for g in range(8):
        code = 16 + g
        placed = False
        for cx in range(ncol - 1, -1, -1):
            if cx != g and not has_k[cx] and len(col_quads[cx]) < col_caps[cx]:
                col_quads[cx].append(code)
                has_k[cx] = True
                placed = True
                break
        assert placed, f"Failed to place K head g={g} caps={col_caps}"

    # 2. Spread 8 V heads (24..31) 1-per-column (prefer columns with cap == 3 and no K yet, cx != g)
    has_v = [False] * ncol
    v_cand_order = sorted(range(ncol), key=lambda cx: (has_k[cx], -col_caps[cx], cx))
    for g in range(8):
        code = 24 + g
        placed = False
        for cx in v_cand_order:
            if cx != g and not has_v[cx] and len(col_quads[cx]) < col_caps[cx]:
                col_quads[cx].append(code)
                has_v[cx] = True
                placed = True
                break
        assert placed, f"Failed to place V head g={g} caps={col_caps}"

    q_next = 0
    for x in range(ncol):
        rem = col_caps[x] - len(col_quads[x])
        assert rem >= 0, (x, col_caps[x], col_quads[x])
        if rem > 0:
            col_quads[x] = list(range(q_next, q_next + rem)) + col_quads[x]
            q_next += rem
    assert q_next == 16, q_next

    order: List[int] = []
    packed: List[int] = []
    for x in range(ncol):
        assert len(col_quads[x]) <= 5, col_quads[x]
        order.extend(col_quads[x])
        word = 0
        for s, code in enumerate(col_quads[x]):
            if code >= 16:
                g = (code - 16) if code < 24 else (code - 24)
                assert x != g, f"Self-loopback on col {x} for kv head {g}"
            word |= (int(code) & 63) << (6 * s)
        packed.append(word)
    assert len(order) == 32 and len(set(order)) == 32
    return order, packed


def permute_qkv_we(w_qkv_kn: torch.Tensor, *, ncol: int = 11, east_x: int = 7) -> torch.Tensor:
    """Reorder QKV ``[K, 4096]`` (32 heads x 128 cols) to match ``build_qkv_we_order(ncol, east_x)``."""
    k, n = w_qkv_kn.shape
    assert n == C.NQKV_T * TILE, (k, n)
    order, _ = build_qkv_we_order(ncol=ncol, east_x=east_x)
    heads = w_qkv_kn.reshape(k, 32, C.HEAD_DIM)
    return heads[:, order, :].reshape(k, n).contiguous()


def pack_we_banklocal_8bank_arena(
    ops_spec: Sequence[Tuple[torch.Tensor, int, int, int]],
    *,
    ncol: int = 11,
    east_x: int = 7,
    west_banks: Tuple[int, ...] = (0, 1, 2, 3),
    east_banks: Tuple[int, ...] = (4, 5, 6, 7),
) -> torch.Tensor:
    """Pack ``(w_kn [K, N], n_groups, piece, ct)`` ops into 50/50 West/East bank-local ``[8, T_per_bank, 32, 32]`` arena.

    West cols ``0..east_x-1`` read ONLY ``west_banks[4]``; East cols ``east_x..ncol-1`` read ONLY ``east_banks[4]``.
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
        w_tot = west_groups(ng, ncol, east_x)
        e_tot = ng - w_tot
        slots_per_group = nq // 4
        total_slots_per_bank = max(w_tot, e_tot) * slots_per_group

        pages = (
            wt.reshape(nq, piece, ng, ct, TILE, TILE)
            .permute(2, 0, 1, 3, 4, 5)
            .contiguous()
            .reshape(ng, nq, pt, TILE, TILE)
        )
        region = torch.zeros(N_DRAM_BANKS, total_slots_per_bank, pt, TILE, TILE, dtype=torch.bfloat16)
        for x in range(ncol):
            p0_x, np_x = split_we(ng, x, ncol, east_x)
            if np_x == 0:
                continue
            is_west = x < east_x
            lx = x if is_west else (x - east_x)
            banks4 = west_banks if is_west else east_banks
            local_p0 = p0_x if is_west else (p0_x - w_tot)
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
    return ttnn.from_torch(c, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
