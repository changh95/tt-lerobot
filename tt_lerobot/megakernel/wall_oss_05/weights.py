"""Wall-OSS-0.5 weight loader, exact fp64 algebraic folding, and 8-bank Blackhole bfp8 arena packers.

Linux 7.0 + TT-KMD 2.9.0 safety: every tensor loaded from ``model.safetensors`` is cloned out of the
file mmap into anonymous RAM so ``ttnn.from_torch`` never pins a >32 MiB ``MAP_PRIVATE`` mmap.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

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


# ------------------------------------------------------------------ Blackhole West/East bank-local helpers
def discover_dram_halves(device=None, ncol: int = 11) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
    """Dynamically discover ``(east_x, west_banks[4], east_banks[4])`` from Blackhole NOC_0 topology.

    Never hardcodes DRAM NOC coordinates — works identically across chips 0/1/3 (``east_x=6``)
    and chip 2 (``east_x=5``).
    """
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


def west_groups(total: int, ncol: int, east_x: int) -> int:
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


def pack_we_banklocal_8bank_arena(
    ops_spec: Sequence[Tuple[torch.Tensor, int, int, int, Optional[Callable[[int, int], int]]]],
    *,
    ncol: int,
    east_x: int,
    west_banks: Tuple[int, ...],
    east_banks: Tuple[int, ...],
    dtype: torch.dtype = torch.bfloat16,
    subs: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, List[int]]:
    """Pack matmul ops into a single 50/50 West/East bank-local 8-bank arena ``[8, T_per_bank, 32, 32]``."""
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    op_tile_offsets: List[int] = []
    cur_tiles = 0

    for idx, (w_kn, ng, piece, ct, col_fn) in enumerate(ops_spec):
        sub = int(subs[idx]) if subs is not None else 1
        op_tile_offsets.append(cur_tiles)
        wt = w_tiles(w_kn.to(dtype))  # [Kt, Nt, 32, 32]
        kt = wt.shape[0]
        assert kt % piece == 0, (kt, piece)
        nq = kt // piece
        pt = ct * piece

        w_slots = 0
        e_slots = 0
        col_slot0 = [0] * ncol
        for x in range(ncol):
            _, np_x = split_we(ng, x, ncol, east_x)
            n_sl = (np_x * sub * nq + 3) // 4
            if x < east_x:
                col_slot0[x] = w_slots
                w_slots += n_sl
            else:
                col_slot0[x] = e_slots
                e_slots += n_sl

        slots_per_bank = max(w_slots, e_slots, 1)
        region = torch.zeros(N_DRAM_BANKS, slots_per_bank, pt, TILE, TILE, dtype=dtype)

        for x in range(ncol):
            p0, np_x = split_we(ng, x, ncol, east_x)
            is_west = x < east_x
            lx = x if is_west else (x - east_x)
            banks = west_banks if is_west else east_banks
            sl0 = col_slot0[x]
            j = 0
            for pi in range(np_x):
                p = p0 + pi
                for sb in range(sub):
                    u = p * sub + sb
                    cols = [col_fn(u, t) if col_fn is not None else (ct * u + t) for t in range(ct)]
                    for q in range(nq):
                        b = banks[(lx + j) & 3]
                        sl = sl0 + (j >> 2)
                        k0 = q * piece
                        k1 = k0 + piece
                        for t in range(ct):
                            region[b, sl, t::ct] = wt[k0:k1, cols[t]]
                        j += 1

        for b in range(N_DRAM_BANKS):
            bank_chunks[b].append(region[b].reshape(-1, TILE, TILE))
        cur_tiles += slots_per_bank * pt

    arena = torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
    return arena, op_tile_offsets


# ------------------------------------------------------------------ Weight Containers
@dataclass
class VisionBlockWeights:
    norm1_w: torch.Tensor   # [1280] bf16
    norm2_w: torch.Tensor   # [1280] bf16
    w_qkv: torch.Tensor     # [1280, 4608] bf16 (Q/K in A|B|C layout, Q pre-scaled by 1/sqrt(80))
    b_qkv: torch.Tensor     # [4608] bf16
    w_proj: torch.Tensor    # [1536, 1280] bf16 (V input 80->96 padded per head)
    b_proj: torch.Tensor    # [1280] bf16
    w_gu: torch.Tensor      # [1280, 7040] bf16 ([gate(3520) | up(3520)], padded 3420->3520)
    b_gate: torch.Tensor    # [3520] bf16
    b_up: torch.Tensor      # [3520] bf16
    w_down: torch.Tensor    # [3520, 1280] bf16
    b_down: torch.Tensor    # [1280] bf16


@dataclass
class PrefixLayerWeights:
    ln1_w: torch.Tensor                 # [2048] bf16
    w_qkv: torch.Tensor                 # [2048, 2560] (layers 0..34) or [2048, 512] (layer 35)
    b_q: Optional[torch.Tensor]         # [2048] bf16 (pre-scaled by 1/sqrt(128)) or None on layer 35
    b_k_f32: torch.Tensor               # [2, 128] fp32 (for exact T_l / D_l RoPE tables!)
    b_v: torch.Tensor                   # [256] bf16
    ln2_w: Optional[torch.Tensor]       # [2048] bf16 (None on layer 35)
    w_o: Optional[torch.Tensor]         # [2048, 2048] bf16
    w_gu: Optional[torch.Tensor]        # [2048, 22528] bf16 ([up(11264) | gate(11264)], padded 11008->11264)
    w_down: Optional[torch.Tensor]      # [11264, 2048] bf16


@dataclass
class ExpertLayerWeights:
    ln1_w: torch.Tensor     # [1024] bf16
    ln2_w: torch.Tensor     # [1024] bf16
    w_q: torch.Tensor       # [1024, 2048] bf16 (pre-scaled by 1/sqrt(128))
    b_q: torch.Tensor       # [2048] bf16 (pre-scaled by 1/sqrt(128))
    w_k: torch.Tensor       # [1024, 256] bf16
    b_k: torch.Tensor       # [256] bf16
    w_v: torch.Tensor       # [1024, 256] bf16
    b_v: torch.Tensor       # [256] bf16
    w_o: torch.Tensor       # [2048, 1024] bf16
    w_gu: torch.Tensor      # [1024, 4096] bf16 ([up(2048) | gate(2048)])
    w_down: torch.Tensor    # [2048, 1024] bf16


@dataclass
class WallOSS05FoldedWeights:
    """All Wall-OSS-0.5 weights loaded into anonymous host RAM & algebraically folded."""

    checkpoint_dir: str
    # Stage 1: Vision
    pe_w: torch.Tensor          # [608, 1280] fp32 (folded Conv3d + rescale/mean/std)
    pe_b: torch.Tensor          # [1280] fp32
    vis_blocks: List[VisionBlockWeights]
    merger_ln_q: torch.Tensor   # [1280] bf16
    merger_m0_w: torch.Tensor   # [5120, 5120] bf16
    merger_m0_b: torch.Tensor   # [5120] bf16
    merger_m2_w: torch.Tensor   # [5120, 2048] bf16
    merger_m2_b: torch.Tensor   # [2048] bf16
    # Stage 2: Prefix
    embed_tokens: torch.Tensor  # [155765, 2048] bf16
    prefix_layers: List[PrefixLayerWeights]
    # Stage 3: Expert
    # Exact fp64 algebraic fold of w1 + w2:
    #   hidden_pre_silu = x_t @ act_win_folded + dof_mask @ act_wdof_folded + time_embed(t_s) @ act_wtime_folded
    act_win_folded: torch.Tensor    # [32, 1024] bf16 (rows 0..25 = (w2_a @ w1_act)^T, rows 26..31 = 0)
    act_wdof_folded: torch.Tensor   # [26, 1024] fp64 ((w2_a @ w1_dof)^T for exact per-request dof_mask bias)
    act_wtime_folded: torch.Tensor  # [1024, 1024] fp64 (w2_t^T for exact per-step time bias)
    act_w3: torch.Tensor            # [1024, 1024] bf16 (w3^T)
    expert_layers: List[ExpertLayerWeights]
    expert_final_norm_w: torch.Tensor  # [1024] bf16 (model.norms.1.weight)
    act_wout: torch.Tensor             # [1024, 32] bf16 (cols 0..25 = action_proj_back^T, cols 26..31 = 0)
    # Quantile normalizers
    state_q01: torch.Tensor     # [26] fp32
    state_q99: torch.Tensor     # [26] fp32
    action_q01: torch.Tensor    # [26] fp32
    action_q99: torch.Tensor    # [26] fp32

    def precompute_step_schedule(
        self,
        num_steps: int,
        dof_mask: Optional[torch.Tensor | np.ndarray] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return exact ``(dt_f32 [N], b_step_bf16 [N, 1024])`` for runtime ``num_steps`` & ``dof_mask``."""
        times = C.inference_times(num_steps)  # [N + 1] fp32
        dts = (times[1:] - times[:-1]).to(torch.float32).contiguous()  # [N]
        te = C.sinusoidal_time_embedding(times[:-1], C.E_HIDDEN).double()  # [N, 1024]
        b_time = te @ self.act_wtime_folded  # [N, 1024] fp64

        if dof_mask is None:
            dm = torch.ones(C.E_ACTION_DIM, dtype=torch.float64)
        else:
            dm_t = torch.as_tensor(dof_mask, dtype=torch.float64)
            if dm_t.ndim > 1:
                dm_t = dm_t.reshape(-1, C.E_ACTION_DIM)[0]
            dm = dm_t.reshape(C.E_ACTION_DIM)
        b_dof = dm @ self.act_wdof_folded  # [1024] fp64
        b_step = (b_time + b_dof[None, :]).to(torch.bfloat16).contiguous()
        return dts, b_step


# ------------------------------------------------------------------ Resolution & Loading
def resolve_wall_oss_05_checkpoint(
    pretrained_name_or_path: str | Path = C.REPO_ID,
    *,
    local_files_only: bool = False,
) -> Path:
    """Resolve local checkpoint directory containing ``model.safetensors``, ``tokenizer.json``, and normalizer safetensors."""
    p = Path(pretrained_name_or_path)
    if p.is_dir() and (p / "model.safetensors").exists():
        return p
    from huggingface_hub import hf_hub_download

    needed = [
        "config.json",
        "tokenizer.json",
        "model.safetensors",
        "policy_preprocessor_step_5_normalizer_processor.safetensors",
        "policy_postprocessor_step_1_unnormalizer_processor.safetensors",
    ]
    last_dir: Optional[Path] = None
    for fn in needed:
        try:
            f = hf_hub_download(str(pretrained_name_or_path), fn, local_files_only=local_files_only)
        except Exception:
            if local_files_only:
                raise
            f = hf_hub_download(str(pretrained_name_or_path), fn, local_files_only=True)
        last_dir = Path(f).parent
    assert last_dir is not None
    return last_dir


def _fold_patch_embed(conv_w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact fp64 fold of Conv3d(3, 1280, (2,14,14)) + rescale/mean/std -> ``(W [608, 1280], b [1280])`` fp32."""
    w = conv_w.double()  # [1280, 3, 2, 14, 14]
    w_eff = w.sum(dim=2)  # [1280, 3, 14, 14] (duplicated temporal frames)
    inv = 1.0 / C.RESCALE_FACTOR  # 255.0
    mean = torch.tensor(C.IMAGE_MEAN, dtype=torch.float64)
    std = torch.tensor(C.IMAGE_STD, dtype=torch.float64)
    w_fold = (w_eff / (inv * std).view(1, 3, 1, 1)).reshape(C.V_HIDDEN, C.V_KP_RAW)  # [1280, 588]
    b_fold = -(w_eff.sum(dim=(2, 3)) * (mean / std).view(1, 3)).sum(dim=1)  # [1280]
    w_kn = torch.zeros(C.V_KP * TILE, C.V_HIDDEN, dtype=torch.float32)
    w_kn[: C.V_KP_RAW, :] = w_fold.t().float()
    return w_kn.contiguous(), b_fold.float().contiguous()


def _pad_last(t: torch.Tensor, target: int) -> torch.Tensor:
    if t.shape[-1] == target:
        return t
    return F.pad(t, (0, target - t.shape[-1]))


def load_wall_oss_05_weights(
    pretrained_name_or_path: str | Path = C.REPO_ID,
    *,
    local_files_only: bool = False,
) -> WallOSS05FoldedWeights:
    """Load, clone out of mmap into anonymous RAM, and algebraically fold all Wall-OSS-0.5 weights."""
    from safetensors import safe_open

    ckpt_dir = resolve_wall_oss_05_checkpoint(pretrained_name_or_path, local_files_only=local_files_only)
    st_path = ckpt_dir / "model.safetensors"

    # Load quantile normalizer stats
    norm_path = ckpt_dir / "policy_preprocessor_step_5_normalizer_processor.safetensors"
    with safe_open(str(norm_path), framework="pt", device="cpu") as nf:
        state_q01 = nf.get_tensor("observation.state.q01").float().clone()
        state_q99 = nf.get_tensor("observation.state.q99").float().clone()
        action_q01 = nf.get_tensor("action.q01").float().clone()
        action_q99 = nf.get_tensor("action.q99").float().clone()

    vgeom = C.build_vision_geometry()
    abc_perm: torch.Tensor = vgeom["abc_perm"]  # [80]

    def _qk_abc(w_80: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        w_h = w_80.float().reshape(C.V_HEADS, C.V_HD_RAW, *w_80.shape[1:])[:, abc_perm] * scale
        pad = w_h.new_zeros(C.V_HEADS, C.V_HD_PAD - C.V_HD_RAW, *w_80.shape[1:])
        return torch.cat([w_h, pad], dim=1).reshape(C.V_HEADS * C.V_HD_PAD, *w_80.shape[1:])

    def _v_pad(w_80: torch.Tensor) -> torch.Tensor:
        w_h = w_80.float().reshape(C.V_HEADS, C.V_HD_RAW, *w_80.shape[1:])
        pad = w_h.new_zeros(C.V_HEADS, C.V_HD_PAD - C.V_HD_RAW, *w_80.shape[1:])
        return torch.cat([w_h, pad], dim=1).reshape(C.V_HEADS * C.V_HD_PAD, *w_80.shape[1:])

    # Stream directly from safe_open and immediately clone every tensor into anonymous RAM!
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        def get(k: str) -> torch.Tensor:
            return f.get_tensor(k).clone()

        # ---------------- Stage 1: Vision (32L Qwen2.5-VL-3B ViT + 2x2 Merger)
        pe_w, pe_b = _fold_patch_embed(get("model.visual.patch_embed.proj.weight"))
        vis_blocks: List[VisionBlockWeights] = []
        for i in range(C.V_DEPTH):
            p = f"model.visual.blocks.{i}."
            qw, kw, vw = get(p + "attn.qkv.weight").split(C.V_HIDDEN, dim=0)
            qb, kb, vb = get(p + "attn.qkv.bias").split(C.V_HIDDEN, dim=0)
            w_qkv = torch.cat([_qk_abc(qw, C.V_Q_SCALE), _qk_abc(kw, 1.0), _v_pad(vw)], dim=0).t().to(torch.bfloat16).contiguous()
            b_qkv = torch.cat([_qk_abc(qb, C.V_Q_SCALE), _qk_abc(kb, 1.0), _v_pad(vb)], dim=0).to(torch.bfloat16).contiguous()

            proj_w = get(p + "attn.proj.weight").float().t().reshape(C.V_HEADS, C.V_HD_RAW, C.V_HIDDEN)
            proj_w = torch.cat([proj_w, proj_w.new_zeros(C.V_HEADS, C.V_HD_PAD - C.V_HD_RAW, C.V_HIDDEN)], dim=1)
            w_proj = proj_w.reshape(C.V_DCTX * TILE, C.V_HIDDEN).to(torch.bfloat16).contiguous()
            b_proj = get(p + "attn.proj.bias").to(torch.bfloat16).contiguous()

            # WallOSS05VisionMLP has fused gate_up_proj: chunk(2, dim=0) -> (gate, up)!
            wg_raw, wu_raw = get(p + "mlp.gate_up_proj.weight").chunk(2, dim=0)
            bg_raw, bu_raw = get(p + "mlp.gate_up_proj.bias").chunk(2, dim=0)
            wg = _pad_last(wg_raw.float().t(), C.V_MLP_PAD)  # [1280, 3520]
            wu = _pad_last(wu_raw.float().t(), C.V_MLP_PAD)  # [1280, 3520]
            w_gu = torch.cat([wg, wu], dim=1).to(torch.bfloat16).contiguous()  # [1280, 7040] ([gate | up])
            b_gate = _pad_last(bg_raw.float(), C.V_MLP_PAD).to(torch.bfloat16).contiguous()
            b_up = _pad_last(bu_raw.float(), C.V_MLP_PAD).to(torch.bfloat16).contiguous()

            wd_raw = get(p + "mlp.down_proj.weight").float().t()  # [3420, 1280]
            w_down = torch.zeros(C.V_MLP_PAD, C.V_HIDDEN, dtype=torch.bfloat16)
            w_down[: C.V_MLP_RAW, :] = wd_raw.to(torch.bfloat16)
            b_down = get(p + "mlp.down_proj.bias").to(torch.bfloat16).contiguous()

            vis_blocks.append(
                VisionBlockWeights(
                    norm1_w=get(p + "norm1.weight").to(torch.bfloat16).contiguous(),
                    norm2_w=get(p + "norm2.weight").to(torch.bfloat16).contiguous(),
                    w_qkv=w_qkv,
                    b_qkv=b_qkv,
                    w_proj=w_proj,
                    b_proj=b_proj,
                    w_gu=w_gu,
                    b_gate=b_gate,
                    b_up=b_up,
                    w_down=w_down.contiguous(),
                    b_down=b_down,
                )
            )

        merger_ln_q = get("model.visual.merger.ln_q.weight").to(torch.bfloat16).contiguous()
        merger_m0_w = get("model.visual.merger.mlp.0.weight").t().to(torch.bfloat16).contiguous()
        merger_m0_b = get("model.visual.merger.mlp.0.bias").to(torch.bfloat16).contiguous()
        merger_m2_w = get("model.visual.merger.mlp.2.weight").t().to(torch.bfloat16).contiguous()
        merger_m2_b = get("model.visual.merger.mlp.2.bias").to(torch.bfloat16).contiguous()

        # ---------------- Stage 2: Prefix VLM (token_type=0, 35 full layers + Layer 35 K/V)
        embed_tokens = get("model.model.embed_tokens.weight").to(torch.bfloat16).contiguous()
        prefix_layers: List[PrefixLayerWeights] = []
        q_dim = C.L_HQ * C.L_HD_RAW   # 2048
        kv_dim = C.L_HKV * C.L_HD_RAW  # 256
        for l in range(C.L_KV_LAYERS):
            p = f"model.model.layers.{l}."
            ln1_w = get(p + "input_layernorms.0.weight").to(torch.bfloat16).contiguous()
            qkv_w = get(p + "self_attn.qkv_proj_experts.0.weight").float()  # [2560, 2048]
            qkv_b = get(p + "self_attn.qkv_proj_experts.0.bias").float()    # [2560]
            wq = qkv_w[:q_dim].t() * C.L_Q_SCALE                           # [2048, 2048]
            wk = qkv_w[q_dim : q_dim + kv_dim].t()                         # [2048, 256]
            wv = qkv_w[q_dim + kv_dim :].t()                               # [2048, 256]
            bq = (qkv_b[:q_dim] * C.L_Q_SCALE).to(torch.bfloat16).contiguous()
            bk = qkv_b[q_dim : q_dim + kv_dim].reshape(C.L_HKV, C.L_HD_RAW).contiguous()
            bv = qkv_b[q_dim + kv_dim :].to(torch.bfloat16).contiguous()

            if l < C.L_FULL_LAYERS:
                w_qkv = torch.cat([wq, wk, wv], dim=1).to(torch.bfloat16).contiguous()  # [2048, 2560]
                w_o = get(p + "self_attn.o_proj_experts.0.weight").t().to(torch.bfloat16).contiguous()
                ln2_w = get(p + "post_attention_layernorms.0.weight").to(torch.bfloat16).contiguous()
                wg_raw, wu_raw = get(p + "moe.experts.0.gate_up_proj.weight").chunk(2, dim=0)
                wu = _pad_last(wu_raw.float().t(), C.L_MLP_PAD)  # [2048, 11264]
                wg = _pad_last(wg_raw.float().t(), C.L_MLP_PAD)  # [2048, 11264]
                w_gu = torch.cat([wu, wg], dim=1).to(torch.bfloat16).contiguous()  # [2048, 22528] ([up | gate])
                wd_raw = get(p + "moe.experts.0.down_proj.weight").t().to(torch.bfloat16)  # [11008, 2048]
                w_down = torch.zeros(C.L_MLP_PAD, C.L_HIDDEN, dtype=torch.bfloat16)
                w_down[: C.L_MLP_RAW, :] = wd_raw
                prefix_layers.append(
                    PrefixLayerWeights(
                        ln1_w=ln1_w, w_qkv=w_qkv, b_q=bq, b_k_f32=bk, b_v=bv,
                        ln2_w=ln2_w, w_o=w_o, w_gu=w_gu, w_down=w_down.contiguous(),
                    )
                )
            else:
                w_kv = torch.cat([wk, wv], dim=1).to(torch.bfloat16).contiguous()  # [2048, 512]
                prefix_layers.append(
                    PrefixLayerWeights(
                        ln1_w=ln1_w, w_qkv=w_kv, b_q=None, b_k_f32=bk, b_v=bv,
                        ln2_w=None, w_o=None, w_gu=None, w_down=None,
                    )
                )

        # ---------------- Stage 3: Action Expert (token_type=1, 36 layers + folded ActionProcessor)
        w1 = get("model.action_preprocessor.w1.weight").double()  # [1024, 52]
        w2 = get("model.action_preprocessor.w2.weight").double()  # [1024, 2048]
        w3 = get("model.action_preprocessor.w3.weight").float()   # [1024, 1024]
        w_out = get("model.action_preprocessor.action_proj_back.weight").float()  # [26, 1024]

        w1_act = w1[:, : C.E_ACTION_DIM]    # [1024, 26]
        w1_dof = w1[:, C.E_ACTION_DIM :]    # [1024, 26]
        w2_a = w2[:, : C.E_HIDDEN]          # [1024, 1024]
        w2_t = w2[:, C.E_HIDDEN :]          # [1024, 1024]

        # Exact fp64 algebraic fold: x_t @ (w2_a @ w1_act)^T + dof @ (w2_a @ w1_dof)^T + te @ w2_t^T
        win_kn = torch.zeros(TILE, C.E_HIDDEN, dtype=torch.bfloat16)
        win_kn[: C.E_ACTION_DIM, :] = (w2_a @ w1_act).t().to(torch.bfloat16)
        wdof_kn = (w2_a @ w1_dof).t().contiguous()   # [26, 1024] fp64
        wtime_kn = w2_t.t().contiguous()             # [1024, 1024] fp64
        act_w3 = w3.t().to(torch.bfloat16).contiguous()

        act_wout = torch.zeros(C.E_HIDDEN, TILE, dtype=torch.bfloat16)
        act_wout[:, : C.E_ACTION_DIM] = w_out.t().to(torch.bfloat16)

        expert_final_norm_w = get("model.model.norms.1.weight").to(torch.bfloat16).contiguous()

        expert_layers: List[ExpertLayerWeights] = []
        for l in range(C.E_DEPTH):
            p = f"model.model.layers.{l}."
            ln1_w = get(p + "input_layernorms.1.weight").to(torch.bfloat16).contiguous()
            ln2_w = get(p + "post_attention_layernorms.1.weight").to(torch.bfloat16).contiguous()
            qkv_w = get(p + "self_attn.qkv_proj_experts.1.weight").float()  # [2560, 1024]
            qkv_b = get(p + "self_attn.qkv_proj_experts.1.bias").float()    # [2560]
            w_q = (qkv_w[:q_dim].t() * C.E_Q_SCALE).to(torch.bfloat16).contiguous()
            b_q = (qkv_b[:q_dim] * C.E_Q_SCALE).to(torch.bfloat16).contiguous()
            w_k = qkv_w[q_dim : q_dim + kv_dim].t().to(torch.bfloat16).contiguous()
            b_k = qkv_b[q_dim : q_dim + kv_dim].to(torch.bfloat16).contiguous()
            w_v = qkv_w[q_dim + kv_dim :].t().to(torch.bfloat16).contiguous()
            b_v = qkv_b[q_dim + kv_dim :].to(torch.bfloat16).contiguous()
            w_o = get(p + "self_attn.o_proj_experts.1.weight").t().to(torch.bfloat16).contiguous()
            wg_raw, wu_raw = get(p + "moe.experts.1.gate_up_proj.weight").chunk(2, dim=0)
            w_gu = torch.cat([wu_raw.t(), wg_raw.t()], dim=1).to(torch.bfloat16).contiguous()  # [1024, 4096] ([up | gate])
            w_down = get(p + "moe.experts.1.down_proj.weight").t().to(torch.bfloat16).contiguous()
            expert_layers.append(
                ExpertLayerWeights(
                    ln1_w=ln1_w, ln2_w=ln2_w,
                    w_q=w_q, b_q=b_q, w_k=w_k, b_k=b_k, w_v=w_v, b_v=b_v,
                    w_o=w_o, w_gu=w_gu, w_down=w_down,
                )
            )

    return WallOSS05FoldedWeights(
        checkpoint_dir=str(ckpt_dir),
        pe_w=pe_w,
        pe_b=pe_b,
        vis_blocks=vis_blocks,
        merger_ln_q=merger_ln_q,
        merger_m0_w=merger_m0_w,
        merger_m0_b=merger_m0_b,
        merger_m2_w=merger_m2_w,
        merger_m2_b=merger_m2_b,
        embed_tokens=embed_tokens,
        prefix_layers=prefix_layers,
        act_win_folded=win_kn.contiguous(),
        act_wdof_folded=wdof_kn,
        act_wtime_folded=wtime_kn,
        act_w3=act_w3,
        expert_layers=expert_layers,
        expert_final_norm_w=expert_final_norm_w,
        act_wout=act_wout.contiguous(),
        state_q01=state_q01,
        state_q99=state_q99,
        action_q01=action_q01,
        action_q99=action_q99,
    )
