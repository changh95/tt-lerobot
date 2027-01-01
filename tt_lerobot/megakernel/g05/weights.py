"""G0.5 checkpoint weight loader, exact norm/scale folding, and 8-bank Blackhole arena packing.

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
    """``[N]`` -> ``[Nt, 32, 32]`` (each row of tile j equals ``v[32j:32j+32]``)."""
    n = v.numel()
    assert n % TILE == 0, n
    return v.reshape(n // TILE, 1, TILE).expand(-1, TILE, TILE).contiguous()


def pad_k_n(w_kn: torch.Tensor, k_pad: int, n_pad: int) -> torch.Tensor:
    out = torch.zeros(k_pad, n_pad, dtype=w_kn.dtype)
    out[: w_kn.shape[0], : w_kn.shape[1]] = w_kn
    return out


def pad_vec(v: torch.Tensor, n_pad: int) -> torch.Tensor:
    out = torch.zeros(n_pad, dtype=v.dtype)
    out[: v.numel()] = v
    return out


def pack_pair_striped_arena(
    ops_spec: Sequence[Tuple[torch.Tensor, int, int, Callable[[int, int], int]]],
    *,
    dtype: torch.dtype = torch.bfloat16,
    ncol: int = 11,
) -> torch.Tensor:
    """Pack a sequence of pair-based matmul ops into one column-staggered 8-bank ``[8, T_per_bank, 32, 32]`` arena.

    Each entry in ``ops_spec`` is ``(w_kn [K, N], np_pairs, piece, pair_col_fn)``.
    Column ``x in 0..ncol-1`` owns ``n_x`` pairs (`p0_x .. p0_x + n_x - 1`) and streams ``n_x * nq`` local pages
    ``j = 0 .. n_x * nq - 1``. Page ``j`` of column ``x`` is placed in DRAM bank ``(x + j) % 8``, so all ``ncol``
    weight-feeder cores hit ALL 8 DRAM banks uniformly on every single iteration ``j`` (zero lockstep collisions!).
    """
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    for w_kn, np_pairs, piece, col_fn in ops_spec:
        wt = w_tiles(w_kn.to(dtype))  # [Kt, Nt, 32, 32]
        kt = wt.shape[0]
        assert kt % piece == 0, (kt, piece)
        nq = kt // piece
        pt = 2 * piece
        bank_pages: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
        for x in range(ncol):
            n_x = np_pairs // ncol + (1 if x < np_pairs % ncol else 0)
            p0_x = x * (np_pairs // ncol) + min(x, np_pairs % ncol)
            j = 0
            for s in range(n_x):
                p = p0_x + s
                c0 = col_fn(p, 0)
                c1 = col_fn(p, 1)
                for q in range(nq):
                    k0 = q * piece
                    k1 = k0 + piece
                    page = torch.empty(pt, TILE, TILE, dtype=dtype)
                    page[0::2] = wt[k0:k1, c0]
                    page[1::2] = wt[k0:k1, c1]
                    bank_pages[(x + j) % N_DRAM_BANKS].append(page)
                    j += 1
        max_slots = max(len(bp) for bp in bank_pages)
        zero_page = torch.zeros(pt, TILE, TILE, dtype=dtype)
        for b in range(N_DRAM_BANKS):
            while len(bank_pages[b]) < max_slots:
                bank_pages[b].append(zero_page)
            bank_chunks[b].append(torch.cat(bank_pages[b], dim=0))
    return torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)


def pack_direct_regions(regions: Sequence[List[torch.Tensor]], *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Pack direct per-item tile blocks striped over all 8 DRAM banks (used by Stage 3 Expert)."""
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    for items in regions:
        n_items = len(items)
        t_item = items[0].shape[0]
        slots = (n_items + N_DRAM_BANKS - 1) // N_DRAM_BANKS
        buf = torch.zeros(N_DRAM_BANKS, slots, t_item, TILE, TILE, dtype=dtype)
        for g, ten in enumerate(items):
            buf[g % N_DRAM_BANKS, g // N_DRAM_BANKS] = ten.to(dtype)
        for b in range(N_DRAM_BANKS):
            bank_chunks[b].append(buf[b].reshape(-1, TILE, TILE))
    return torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)


@dataclass
class VisionLayerWeights:
    """Folded Qwen3.5 Vision block weights (``W`` stored as ``[K, N]`` fp32)."""

    w_qkv: torch.Tensor  # [1024, 3072] (LN1 gamma folded; Q scaled by 1/8)
    b_qkv: torch.Tensor  # [3072] (LN1 beta @ W_qkv + b; Q scaled by 1/8)
    w_o: torch.Tensor  # [1024, 1024]
    b_o: torch.Tensor  # [1024]
    w_fc1: torch.Tensor  # [1024, 4096] (LN2 gamma folded)
    b_fc1: torch.Tensor  # [4096] (LN2 beta @ W_fc1 + b)
    w_fc2: torch.Tensor  # [4096, 1024]
    b_fc2: torch.Tensor  # [1024]


@dataclass
class GDNLayerWeights:
    """Folded G05GatedDeltaNet VLM layer weights."""

    layer_idx: int
    w_in_qkvz: torch.Tensor  # [2048, 8192] (RMS1 (1+g) folded; [Q(2048)|K(2048)|V(2048)|Z(2048)])
    w_in_ab: torch.Tensor  # [2048, 32] (RMS1 (1+g) folded; cols 0..15=a, cols 16..31=b; kept in bf16)
    conv_w: torch.Tensor  # [4, 6144] (taps k=0..3: conv1d.weight[:, 0, 3-k], so tap 0 multiplies x[t], tap 3 x[t-3])
    neg_a: torch.Tensor  # [16] fp32 = -exp(A_log)
    dt_bias: torch.Tensor  # [16] fp32
    norm_w: torch.Tensor  # [128] fp32 (Qwen3_5RMSNormGated weight, NOT 1+w!)
    w_o: torch.Tensor  # [2048, 2048]
    w_gu: torch.Tensor  # [2048, 12288] (RMS2 (1+g) folded; [up(6144)|gate(6144)])
    w_down: torch.Tensor  # [6144, 2048]


@dataclass
class FullAttnLayerWeights:
    """Folded Qwen3_5Attention VLM layer weights (layers 3, 7, 11, 15, 19, 23)."""

    layer_idx: int
    is_last: bool  # layer 23 only computes K, V!
    w_qkv: torch.Tensor  # l<23: [2048, 5120] ([Q(2048)|Gate(2048)|K(512)|V(512)]); l==23: [2048, 1024] ([K|V])
    q_norm_scaled: torch.Tensor  # [256] fp32 = (1 + q_norm.weight) * (1/16)
    k_norm_1p: torch.Tensor  # [256] fp32 = (1 + k_norm.weight)
    w_o: Optional[torch.Tensor]  # [2048, 2048] (None on layer 23)
    w_gu: Optional[torch.Tensor]  # [2048, 12288] (None on layer 23)
    w_down: Optional[torch.Tensor]  # [6144, 2048] (None on layer 23)


@dataclass
class ExpertLayerWeights:
    """Action Expert layer weights (AdaRMS scale/shift/gate applied dynamically per Euler step)."""

    layer_idx: int
    is_cross: bool  # True on layers {3, 7, 11, 15, 19, 23}
    w_qkv: torch.Tensor  # [1024, 5120] ([Q(2048)|Gate(2048)|K(512)|V(512)])
    q_norm_scaled: torch.Tensor  # [256] fp32 = (1 + q_norm.weight) * (1/16)
    k_norm_1p: torch.Tensor  # [256] fp32 = (1 + k_norm.weight)
    w_o: torch.Tensor  # [2048, 1024]
    w_gu: torch.Tensor  # [1024, 8192] ([up(4096)|gate(4096)])
    w_down: torch.Tensor  # [4096, 1024]
    # AdaRMS dense weights (evaluated on host per boot / num_steps reconfiguration -> uploaded to fixed DRAM)
    ada1_w: torch.Tensor  # [3072, 1024]
    ada1_b: torch.Tensor  # [3072]
    ada2_w: torch.Tensor  # [3072, 1024]
    ada2_b: torch.Tensor  # [3072]


@dataclass
class G05FoldedWeights:
    """All weights of G0.5 loaded into anonymous host RAM and norm-folded."""

    repo_id: str
    snapshot_dir: str
    config_json: Dict[str, Any]
    # Vision
    w_patch: torch.Tensor  # [1536, 1024]
    pos_plus_b_patch: torch.Tensor  # [256, 1024]
    cos_vis: torch.Tensor  # [256, 64]
    sin_vis_signed: torch.Tensor  # [256, 64]
    vision_layers: List[VisionLayerWeights]
    w_mfc1: torch.Tensor  # [4096, 4096] (merger.norm gamma folded)
    b_mfc1: torch.Tensor  # [4096] (merger.norm beta folded)
    w_mfc2: torch.Tensor  # [4096, 2048]
    b_mfc2: torch.Tensor  # [2048]
    # Prefix / VLM
    embed_tokens: torch.Tensor  # [V, 2048] bf16
    w_prop1: torch.Tensor  # [32, 2048]
    b_prop1: torch.Tensor  # [2048]
    w_prop2: torch.Tensor  # [2048, 2048] (proprio LN gamma folded)
    b_prop2: torch.Tensor  # [2048] (proprio LN beta folded)
    vlm_layers: List[Any]  # 24 entries: GDNLayerWeights or FullAttnLayerWeights
    # Expert
    w_exp_in: torch.Tensor  # [32, 1024]
    b_exp_in: torch.Tensor  # [1024]
    w_exp_out: torch.Tensor  # [1024, 32]
    b_exp_out: torch.Tensor  # [32]
    time_in_w: torch.Tensor  # [1024, 1024]
    time_in_b: torch.Tensor  # [1024]
    time_out_w: torch.Tensor  # [1024, 1024]
    time_out_b: torch.Tensor  # [1024]
    ada_final_w: torch.Tensor  # [3072, 1024]
    ada_final_b: torch.Tensor  # [3072]
    expert_layers: List[ExpertLayerWeights]
    # Processor quantile stats
    state_q01: torch.Tensor  # [20]
    state_q99: torch.Tensor  # [20]
    action_q01: torch.Tensor  # [32, 20]
    action_q99: torch.Tensor  # [32, 20]

    def build_adarms_schedule_tiles(self, num_steps: int, dt: Optional[float] = None) -> torch.Tensor:
        """Compute per-step AdaRMS modulation tiles ``[MAX_NUM_STEPS, 146, 32, 32, 32]`` bf16.

        For each step ``s`` (``t_s = 1.0 + s * dt``):
          - For layer ``l in 0..23`` (6 vectors at base ``6 * l``):
              ``0: (1 + scale1)``, ``1: shift1``, ``2: gate1``,
              ``3: (1 + scale2)``, ``4: shift2``, ``5: gate2``
          - Final norm (2 vectors at base ``144``):
              ``144: (1 + scale_f)``, ``145: shift_f``
        """
        step_dt = (-1.0 / float(num_steps)) if dt is None else float(dt)
        out = torch.zeros(C.MAX_NUM_STEPS, C.E_ADA_VECS_PER_STEP, C.E_D, TILE, TILE, dtype=torch.bfloat16)
        for s in range(num_steps):
            t_val = 1.0 + s * step_dt
            emb = C.encode_flow_timestep(t_val, C.E_HIDDEN)
            tc = F.silu(F.linear(F.silu(F.linear(emb, self.time_in_w, self.time_in_b)), self.time_out_w, self.time_out_b))
            for l, lay in enumerate(self.expert_layers):
                m1 = F.linear(tc, lay.ada1_w, lay.ada1_b)
                s1, b1, g1 = m1.chunk(3, dim=-1)
                m2 = F.linear(tc, lay.ada2_w, lay.ada2_b)
                s2, b2, g2 = m2.chunk(3, dim=-1)
                base = 6 * l
                out[s, base + 0] = row_bcast_tiles(1.0 + s1).to(torch.bfloat16)
                out[s, base + 1] = row_bcast_tiles(b1).to(torch.bfloat16)
                out[s, base + 2] = row_bcast_tiles(g1).to(torch.bfloat16)
                out[s, base + 3] = row_bcast_tiles(1.0 + s2).to(torch.bfloat16)
                out[s, base + 4] = row_bcast_tiles(b2).to(torch.bfloat16)
                out[s, base + 5] = row_bcast_tiles(g2).to(torch.bfloat16)
            mf = F.linear(tc, self.ada_final_w, self.ada_final_b)
            sf, bf, _ = mf.chunk(3, dim=-1)
            out[s, 144] = row_bcast_tiles(1.0 + sf).to(torch.bfloat16)
            out[s, 145] = row_bcast_tiles(bf).to(torch.bfloat16)
        return out

    def build_adarms_compact(self, num_steps: int, dt: Optional[float] = None) -> torch.Tensor:
        """Compute compact per-owner AdaRMS vectors in EXACT TRISC consumption order: ``[32 * 73 * 32, 32]`` bf16.

        For each Owner ``n in 0..31``, packs ``MAX_NUM_STEPS * 146 = 2336 = 73 * 32`` rows of 32 bf16 scalars
        into 73 standard ``[32, 32]`` tiles (149.5 KB per Owner core -> 100% L1-resident at boot!).
        Consumption order within step ``s`` (``idx = s * 146 + v``):
          - ``v = 0, 1``: ``(1 + s1[0]), b1[0]``
          - For ``l = 0..23`` (base ``2 + 6 * l``):
              ``+0: g1[l]``, ``+1: (1 + s2[l])``, ``+2: b2[l]``, ``+3: g2[l]``,
              ``+4: (1 + s1[l+1])`` (or ``1 + sf`` on ``l==23``),
              ``+5: b1[l+1]`` (or ``bf`` on ``l==23``).
        """
        step_dt = (-1.0 / float(num_steps)) if dt is None else float(dt)
        vecs = torch.zeros(C.MAX_NUM_STEPS, C.E_ADA_VECS_PER_STEP, C.E_HIDDEN, dtype=torch.bfloat16)
        for s in range(num_steps):
            t_val = 1.0 + s * step_dt
            emb = C.encode_flow_timestep(t_val, C.E_HIDDEN)
            tc = F.silu(F.linear(F.silu(F.linear(emb, self.time_in_w, self.time_in_b)), self.time_out_w, self.time_out_b))
            s1s, b1s, g1s, s2s, b2s, g2s = [], [], [], [], [], []
            for lay in self.expert_layers:
                s1, b1, g1 = F.linear(tc, lay.ada1_w, lay.ada1_b).chunk(3, dim=-1)
                s2, b2, g2 = F.linear(tc, lay.ada2_w, lay.ada2_b).chunk(3, dim=-1)
                s1s.append(1.0 + s1)
                b1s.append(b1)
                g1s.append(g1)
                s2s.append(1.0 + s2)
                b2s.append(b2)
                g2s.append(g2)
            sf, bf, _ = F.linear(tc, self.ada_final_w, self.ada_final_b).chunk(3, dim=-1)
            vecs[s, 0] = s1s[0].to(torch.bfloat16)
            vecs[s, 1] = b1s[0].to(torch.bfloat16)
            for l in range(C.E_L):
                base = 2 + 6 * l
                vecs[s, base + 0] = g1s[l].to(torch.bfloat16)
                vecs[s, base + 1] = s2s[l].to(torch.bfloat16)
                vecs[s, base + 2] = b2s[l].to(torch.bfloat16)
                vecs[s, base + 3] = g2s[l].to(torch.bfloat16)
                if l + 1 < C.E_L:
                    vecs[s, base + 4] = s1s[l + 1].to(torch.bfloat16)
                    vecs[s, base + 5] = b1s[l + 1].to(torch.bfloat16)
                else:
                    vecs[s, base + 4] = (1.0 + sf).to(torch.bfloat16)
                    vecs[s, base + 5] = bf.to(torch.bfloat16)
        # [16, 146, 32, 32] -> [32, 2336, 32] -> [32 * 2336, 32] tiled
        return vecs.reshape(C.MAX_NUM_STEPS * C.E_ADA_VECS_PER_STEP, C.E_D, TILE).permute(1, 0, 2).contiguous().reshape(-1, TILE)


def resolve_snapshot(repo_or_dir: str) -> str:
    p = Path(repo_or_dir)
    if p.is_dir() and (p / "model.safetensors").exists():
        return str(p)
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(repo_or_dir, local_files_only=True)
    except Exception:
        return snapshot_download(repo_or_dir)


def _deinterleave_q_gate_weight(w_q_proj_out_in: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    """Reorder Qwen3.5 ``q_proj.weight [2*H*HD, K]`` from per-head ``[Q_h, Gate_h]`` to ``[K, 2*H*HD]``
    with contiguous ``[Q_all (H*HD) | Gate_all (H*HD)]`` columns.
    """
    k = w_q_proj_out_in.shape[1]
    w = w_q_proj_out_in.reshape(num_heads, 2, head_dim, k)
    wq = w[:, 0].reshape(num_heads * head_dim, k).t()  # [K, H*HD]
    wg = w[:, 1].reshape(num_heads * head_dim, k).t()  # [K, H*HD]
    return torch.cat([wq, wg], dim=1).contiguous()


def _fallback_vision_interpolation_indices_and_weights(
    grid_thw: torch.Tensor,
    num_grid_per_side: int,
    mode: str = "bilinear",
    align_corners: bool = False,
    spatial_merge_size: int = 1,
    padding: str = "border",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Standalone equivalent of ``transformers.vision_utils.get_vision_interpolation_indices_and_weights``."""
    side = int(num_grid_per_side)
    merge = int(spatial_merge_size)
    device = grid_thw.device

    counts = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
    heights = torch.repeat_interleave(grid_thw[:, 1], counts)
    widths = torch.repeat_interleave(grid_thw[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(counts.sum(), device=device) - starts) % (heights * widths)

    blocks_w = widths // merge
    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row = block_row * merge + in_row
    col = block_col * merge + in_col

    def _axis(index: torch.Tensor, size: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        idx = index.to(torch.float32)
        if align_corners:
            src = idx * (side - 1) / torch.clamp(size - 1, min=1)
        else:
            src = (idx + 0.5) * side / size - 0.5
        floor = torch.floor(src)
        if mode == "bilinear":
            offsets = torch.arange(0, 2, device=device)
        elif mode == "bicubic":
            offsets = torch.arange(-1, 3, device=device)
        else:
            raise ValueError(f"Unsupported interpolation mode {mode!r}")
        raw_taps = floor.long()[:, None] + offsets
        taps = raw_taps.clamp(0, side - 1)
        distance = (src[:, None] - floor[:, None] - offsets).abs()
        if mode == "bilinear":
            weights = (1 - distance).clamp(min=0)
        else:
            a = -0.75
            near = ((a + 2) * distance - (a + 3)) * distance * distance + 1
            far = ((a * distance - 5 * a) * distance + 8 * a) * distance - 4 * a
            weights = torch.where(distance <= 1, near, far)
        if padding == "zeros":
            weights = weights * ((raw_taps >= 0) & (raw_taps <= side - 1))
        return taps, weights

    h_taps, h_weights = _axis(row, heights)
    w_taps, w_weights = _axis(col, widths)
    n = h_taps.shape[1]
    indices = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, n * n)
    weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, n * n)
    return indices, weights


def load_g05_weights(repo_or_dir: str = "lerobot/g05_libero") -> G05FoldedWeights:
    """Load, clone out of mmap, and algebraically fold all G0.5 norms & projections."""
    try:
        from transformers.vision_utils import get_vision_interpolation_indices_and_weights
    except ImportError:
        get_vision_interpolation_indices_and_weights = _fallback_vision_interpolation_indices_and_weights

    snap = resolve_snapshot(repo_or_dir)
    cfg = json.loads((Path(snap) / "config.json").read_text())

    # Quantile normalization stats (cloned out of mmap)
    pre_st = Path(snap) / "policy_preprocessor_step_4_normalizer_processor.safetensors"
    post_st = Path(snap) / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    with safe_open(str(pre_st), framework="pt") as f:
        state_q01 = f.get_tensor("observation.state.q01").float().clone()
        state_q99 = f.get_tensor("observation.state.q99").float().clone()
        action_q01 = f.get_tensor("action.q01").float().clone()
        action_q99 = f.get_tensor("action.q99").float().clone()
    if post_st.exists():
        with safe_open(str(post_st), framework="pt") as f:
            action_q01 = f.get_tensor("action.q01").float().clone()
            action_q99 = f.get_tensor("action.q99").float().clone()

    vis_q_scale = 1.0 / math.sqrt(float(C.V_HD_DIM))  # 0.125

    with safe_open(os.path.join(snap, "model.safetensors"), framework="pt") as f:

        def get_f32(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.float32).clone()

        def get_bf16(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.bfloat16).clone()

        # ---------------- Stage 1: Vision Tower (24L) + Merger
        vp = "backend.model.vision_tower"
        # patch_embed.proj.weight: [1024, 3, 2, 16, 16] -> [1536, 1024]
        w_patch = get_f32(f"{vp}.patch_embed.proj.weight").reshape(C.V_HIDDEN, C.PATCH_IN_DIM).t().contiguous()
        b_patch = get_f32(f"{vp}.patch_embed.proj.bias")  # [1024]

        pos_table = get_f32(f"{vp}.pos_embed.weight")  # [2304, 1024]
        grid = torch.tensor([[1, C.GRID_SIDE, C.GRID_SIDE]], dtype=torch.long)
        interp_idx, interp_w = get_vision_interpolation_indices_and_weights(
            grid,
            num_grid_per_side=int(round(math.sqrt(pos_table.shape[0]))),
            mode="bilinear",
            align_corners=True,
            spatial_merge_size=C.SPATIAL_MERGE_SIZE,
        )
        pos_interp = (pos_table[interp_idx] * interp_w[:, :, None]).sum(dim=1)  # [256, 1024]
        pos_plus_b_patch = (pos_interp + b_patch[None, :]).contiguous()
        cos_vis, sin_vis_signed = C.build_vision_axial_rope_cos_sin_signed()

        vision_layers: List[VisionLayerWeights] = []
        for l in range(C.V_L):
            lp = f"{vp}.blocks.{l}"
            g1 = get_f32(f"{lp}.norm1.weight")
            b1 = get_f32(f"{lp}.norm1.bias")
            w_qkv_raw = get_f32(f"{lp}.attn.qkv.weight").t()  # [1024, 3072] ([Q|K|V])
            b_qkv_raw = get_f32(f"{lp}.attn.qkv.bias")  # [3072]
            # Scale Q columns (0..1023) by 1/sqrt(64) = 0.125
            w_qkv_raw[:, : C.V_HIDDEN] *= vis_q_scale
            b_qkv_raw[: C.V_HIDDEN] *= vis_q_scale
            w_qkv = (w_qkv_raw * g1[:, None]).contiguous()
            b_qkv = (b_qkv_raw + b1 @ w_qkv_raw).contiguous()

            w_o = get_f32(f"{lp}.attn.proj.weight").t().contiguous()
            b_o = get_f32(f"{lp}.attn.proj.bias")

            g2 = get_f32(f"{lp}.norm2.weight")
            b2 = get_f32(f"{lp}.norm2.bias")
            w_fc1_raw = get_f32(f"{lp}.mlp.linear_fc1.weight").t()
            b_fc1_raw = get_f32(f"{lp}.mlp.linear_fc1.bias")
            w_fc1 = (w_fc1_raw * g2[:, None]).contiguous()
            b_fc1 = (b_fc1_raw + b2 @ w_fc1_raw).contiguous()

            w_fc2 = get_f32(f"{lp}.mlp.linear_fc2.weight").t().contiguous()
            b_fc2 = get_f32(f"{lp}.mlp.linear_fc2.bias")
            vision_layers.append(VisionLayerWeights(w_qkv, b_qkv, w_o, b_o, w_fc1, b_fc1, w_fc2, b_fc2))

        gm = get_f32(f"{vp}.merger.norm.weight").repeat(4)  # [4096]
        bm = get_f32(f"{vp}.merger.norm.bias").repeat(4)  # [4096]
        w_mfc1_raw = get_f32(f"{vp}.merger.linear_fc1.weight").t()  # [4096, 4096]
        b_mfc1_raw = get_f32(f"{vp}.merger.linear_fc1.bias")  # [4096]
        w_mfc1 = (w_mfc1_raw * gm[:, None]).contiguous()
        b_mfc1 = (b_mfc1_raw + bm @ w_mfc1_raw).contiguous()
        w_mfc2 = get_f32(f"{vp}.merger.linear_fc2.weight").t().contiguous()  # [4096, 2048]
        b_mfc2 = get_f32(f"{vp}.merger.linear_fc2.bias")  # [2048]

        # ---------------- Stage 2: Proprio Embedder + 24L Hybrid Qwen3.5 VLM
        pp = "backend.model.proprio_embedder.mlp"
        w_prop1 = pad_k_n(get_f32(f"{pp}.0.weight").t(), TILE, C.P_HIDDEN)  # [32, 2048]
        b_prop1 = get_f32(f"{pp}.0.bias")  # [2048]
        gp = get_f32(f"{pp}.2.weight")  # [2048]
        bp = get_f32(f"{pp}.2.bias")  # [2048]
        w_prop2_raw = get_f32(f"{pp}.3.weight").t()  # [2048, 2048]
        b_prop2_raw = get_f32(f"{pp}.3.bias")  # [2048]
        w_prop2 = (w_prop2_raw * gp[:, None]).contiguous()
        b_prop2 = (b_prop2_raw + bp @ w_prop2_raw).contiguous()

        tp = "backend.model.vlm"
        embed_tokens = get_bf16(f"{tp}.input_proj.weight")  # [252185, 2048]

        vlm_layers: List[Any] = []
        full_set = set(C.P_FULL_LAYERS)
        for l in range(C.P_L):
            lp = f"{tp}.layers.{l}"
            g1 = 1.0 + get_f32(f"{lp}.input_layernorm.weight")  # Qwen3_5RMSNorm is (1 + weight)!
            if l not in full_set:
                # G05GatedDeltaNet layer
                w_qkv = get_f32(f"{lp}.linear_attn.in_proj_qkv.weight").t() * g1[:, None]  # [2048, 6144]
                w_z = get_f32(f"{lp}.linear_attn.in_proj_z.weight").t() * g1[:, None]  # [2048, 2048]
                w_in_qkvz = torch.cat([w_qkv, w_z], dim=1).contiguous()  # [2048, 8192]
                w_a = get_f32(f"{lp}.linear_attn.in_proj_a.weight").t() * g1[:, None]  # [2048, 16]
                w_b = get_f32(f"{lp}.linear_attn.in_proj_b.weight").t() * g1[:, None]  # [2048, 16]
                w_in_ab = torch.cat([w_a, w_b], dim=1).contiguous()  # [2048, 32]
                # conv1d.weight: [6144, 1, 4], index 3 multiplies x[t], index 2 x[t-1], index 1 x[t-2], index 0 x[t-3]
                cw = get_f32(f"{lp}.linear_attn.conv1d.weight").squeeze(1)  # [6144, 4]
                conv_w = torch.stack([cw[:, 3], cw[:, 2], cw[:, 1], cw[:, 0]], dim=0).contiguous()  # [4, 6144]
                neg_a = -get_f32(f"{lp}.linear_attn.A_log").exp().contiguous()  # [16]
                dt_bias = get_f32(f"{lp}.linear_attn.dt_bias").contiguous()  # [16]
                norm_w = get_f32(f"{lp}.linear_attn.norm.weight").contiguous()  # [128] (NO 1+!)
                w_o = get_f32(f"{lp}.linear_attn.out_proj.weight").t().contiguous()
                g2 = 1.0 + get_f32(f"{lp}.post_attention_layernorm.weight")
                w_up = get_f32(f"{lp}.mlp.up_proj.weight").t() * g2[:, None]
                w_gate = get_f32(f"{lp}.mlp.gate_proj.weight").t() * g2[:, None]
                w_gu = torch.cat([w_up, w_gate], dim=1).contiguous()
                w_down = get_f32(f"{lp}.mlp.down_proj.weight").t().contiguous()
                vlm_layers.append(
                    GDNLayerWeights(l, w_in_qkvz, w_in_ab, conv_w, neg_a, dt_bias, norm_w, w_o, w_gu, w_down)
                )
            else:
                # FullAttention layer (3, 7, 11, 15, 19, 23)
                is_last = (l == C.P_L - 1)
                wk = get_f32(f"{lp}.self_attn.k_proj.weight").t() * g1[:, None]  # [2048, 512]
                wv = get_f32(f"{lp}.self_attn.v_proj.weight").t() * g1[:, None]  # [2048, 512]
                q_norm_scaled = (1.0 + get_f32(f"{lp}.self_attn.q_norm.weight")) * C.E_Q_SCALE
                k_norm_1p = 1.0 + get_f32(f"{lp}.self_attn.k_norm.weight")
                if is_last:
                    # Layer 23 only needs K and V for ActionExpert cache!
                    w_qkv = torch.cat([wk, wv], dim=1).contiguous()  # [2048, 1024]
                    vlm_layers.append(FullAttnLayerWeights(l, True, w_qkv, q_norm_scaled, k_norm_1p, None, None, None))
                else:
                    wqg = _deinterleave_q_gate_weight(
                        get_f32(f"{lp}.self_attn.q_proj.weight"), C.P_HQ, C.P_HD_DIM
                    ) * g1[:, None]  # [2048, 4096]
                    w_qkv = torch.cat([wqg, wk, wv], dim=1).contiguous()  # [2048, 5120]
                    w_o = get_f32(f"{lp}.self_attn.o_proj.weight").t().contiguous()
                    g2 = 1.0 + get_f32(f"{lp}.post_attention_layernorm.weight")
                    w_up = get_f32(f"{lp}.mlp.up_proj.weight").t() * g2[:, None]
                    w_gate = get_f32(f"{lp}.mlp.gate_proj.weight").t() * g2[:, None]
                    w_gu = torch.cat([w_up, w_gate], dim=1).contiguous()
                    w_down = get_f32(f"{lp}.mlp.down_proj.weight").t().contiguous()
                    vlm_layers.append(
                        FullAttnLayerWeights(l, False, w_qkv, q_norm_scaled, k_norm_1p, w_o, w_gu, w_down)
                    )

        # ---------------- Stage 3: Action Expert (24L + AdaRMS)
        ep = "backend.model.action_expert"
        w_exp_in = pad_k_n(get_f32(f"{ep}.input_proj.weight").t(), TILE, C.E_HIDDEN)  # [32, 1024]
        b_exp_in = get_f32(f"{ep}.input_proj.bias")  # [1024]
        w_exp_out = pad_k_n(get_f32(f"{ep}.output_proj.weight").t(), C.E_HIDDEN, TILE)  # [1024, 32]
        b_exp_out = pad_vec(get_f32(f"{ep}.output_proj.bias"), TILE)  # [32]
        time_in_w = get_f32(f"{ep}.time_mlp_in.weight")
        time_in_b = get_f32(f"{ep}.time_mlp_in.bias")
        time_out_w = get_f32(f"{ep}.time_mlp_out.weight")
        time_out_b = get_f32(f"{ep}.time_mlp_out.bias")
        ada_final_w = get_f32(f"{ep}.norm.dense.weight")
        ada_final_b = get_f32(f"{ep}.norm.dense.bias")

        expert_layers: List[ExpertLayerWeights] = []
        for l in range(C.E_L):
            lp = f"{ep}.layers.{l}"
            is_cross = l in full_set
            wqg = _deinterleave_q_gate_weight(
                get_f32(f"{lp}.self_attn.q_proj.weight"), C.E_HQ, C.E_HD_DIM
            )  # [1024, 4096]
            wk = get_f32(f"{lp}.self_attn.k_proj.weight").t()  # [1024, 512]
            wv = get_f32(f"{lp}.self_attn.v_proj.weight").t()  # [1024, 512]
            w_qkv = torch.cat([wqg, wk, wv], dim=1).contiguous()  # [1024, 5120]
            q_norm_scaled = (1.0 + get_f32(f"{lp}.self_attn.q_norm.weight")) * C.E_Q_SCALE
            k_norm_1p = 1.0 + get_f32(f"{lp}.self_attn.k_norm.weight")
            w_o = get_f32(f"{lp}.self_attn.o_proj.weight").t().contiguous()
            w_up = get_f32(f"{lp}.mlp.up_proj.weight").t()
            w_gate = get_f32(f"{lp}.mlp.gate_proj.weight").t()
            w_gu = torch.cat([w_up, w_gate], dim=1).contiguous()
            w_down = get_f32(f"{lp}.mlp.down_proj.weight").t().contiguous()
            ada1_w = get_f32(f"{lp}.input_layernorm.dense.weight")
            ada1_b = get_f32(f"{lp}.input_layernorm.dense.bias")
            ada2_w = get_f32(f"{lp}.post_attention_layernorm.dense.weight")
            ada2_b = get_f32(f"{lp}.post_attention_layernorm.dense.bias")
            expert_layers.append(
                ExpertLayerWeights(
                    l, is_cross, w_qkv, q_norm_scaled, k_norm_1p, w_o, w_gu, w_down, ada1_w, ada1_b, ada2_w, ada2_b
                )
            )

    return G05FoldedWeights(
        repo_id=repo_or_dir,
        snapshot_dir=snap,
        config_json=cfg,
        w_patch=w_patch,
        pos_plus_b_patch=pos_plus_b_patch,
        cos_vis=cos_vis,
        sin_vis_signed=sin_vis_signed,
        vision_layers=vision_layers,
        w_mfc1=w_mfc1,
        b_mfc1=b_mfc1,
        w_mfc2=w_mfc2,
        b_mfc2=b_mfc2,
        embed_tokens=embed_tokens,
        w_prop1=w_prop1,
        b_prop1=b_prop1,
        w_prop2=w_prop2,
        b_prop2=b_prop2,
        vlm_layers=vlm_layers,
        w_exp_in=w_exp_in,
        b_exp_in=b_exp_in,
        w_exp_out=w_exp_out,
        b_exp_out=b_exp_out,
        time_in_w=time_in_w,
        time_in_b=time_in_b,
        time_out_w=time_out_w,
        time_out_b=time_out_b,
        ada_final_w=ada_final_w,
        ada_final_b=ada_final_b,
        expert_layers=expert_layers,
        state_q01=state_q01,
        state_q99=state_q99,
        action_q01=action_q01,
        action_q99=action_q99,
    )
