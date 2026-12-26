"""EO-1 (`lerobot/eo1-base`) weight loader, exact fp64 algebraic folds, and 50/50 8-bank Blackhole arena packers.

Linux 7.0 + TT-KMD 2.9.0 safety: every tensor loaded from safetensors is immediately cloned out of
the file mmap into anonymous RAM so ``ttnn.from_torch`` never pins a >32 MiB ``MAP_PRIVATE`` mmap.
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


def _pad_last(t: torch.Tensor, target: int) -> torch.Tensor:
    if t.shape[-1] == target:
        return t
    return F.pad(t, [0, target - t.shape[-1]])


# ------------------------------------------------------------------ Dynamic Blackhole West/East DRAM Helpers
def discover_dram_halves(device=None, ncol: int = 11) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
    """Dynamically discover ``(east_x, west_banks[4], east_banks[4])`` from Blackhole NOC_0 topology.

    NEVER hardcodes DRAM NOC coordinates — works identically on Chip 2 (``east_x=5``) and Chips 0/1/3 (``east_x=6``)!
    """
    if device is None:
        return 5, (0, 1, 2, 3), (4, 5, 6, 7)
    import ttnn

    opt0 = [(int(c.x), int(c.y)) for c in device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)]
    west_banks = tuple(b for b, (cx, _) in enumerate(opt0) if cx == 0)
    east_banks = tuple(b for b, (cx, _) in enumerate(opt0) if cx > 0)
    assert len(west_banks) == 4 and len(east_banks) == 4, opt0
    east_x = opt0[east_banks[0]][0]
    assert 1 <= east_x < ncol, f"Unexpected east_x={east_x} for ncol={ncol}"
    return int(east_x), west_banks, east_banks


def west_groups_prop(total: int, ncol: int, east_x: int) -> int:
    """Proportional West-half group count (compute-balanced, used for Vision)."""
    return (total * east_x + (ncol >> 1)) // ncol


def split_we(total: int, x: int, ncol: int, east_x: int, *, exact_half: bool = False) -> Tuple[int, int]:
    """Split ``total`` groups across West (``0..east_x-1``) and East (``east_x..ncol-1``) columns.

    When ``exact_half=True`` (used for the shared 36L LLM backbone!), splits ``total`` **50/50**
    between the 4 West DRAM banks and 4 East DRAM banks (``w_tot = total // 2``), giving literal
    ``150.00 pages/bank`` perfect DRAM balance across ALL 8 Blackhole banks on BOTH Chip 2 (``east_x=5``)
    and Chips 0/1/3 (``east_x=6``)!
    """
    w_tot = (total // 2) if exact_half else west_groups_prop(total, ncol, east_x)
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
    exact_half: bool = False,
) -> Tuple[torch.Tensor, List[int]]:
    """Pack matmul ops into ONE West/East bank-local 8-bank arena ``[8, T_per_bank, 32, 32]``.

    Returns ``(arena [8, T_total, 32, 32], op_tile_offsets)``.
    """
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
            _, np_x = split_we(ng, x, ncol, east_x, exact_half=exact_half)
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
            p0, np_x = split_we(ng, x, ncol, east_x, exact_half=exact_half)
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
    w_proj: torch.Tensor    # [1536, 1280] bf16
    b_proj: torch.Tensor    # [1280] bf16
    w_gu: torch.Tensor      # [1280, 7040] bf16 ([gate(3520) | up(3520)])
    b_gate: torch.Tensor    # [3520] bf16
    b_up: torch.Tensor      # [3520] bf16
    w_down: torch.Tensor    # [3520, 1280] bf16
    b_down: torch.Tensor    # [1280] bf16


@dataclass
class DecoderLayerWeights:
    ln1_w: torch.Tensor     # [2048] bf16
    w_qkv: torch.Tensor     # [2048, 2560] bf16 ([Q(2048)*scale | K(256) | V(256)])
    b_q: torch.Tensor       # [2048] bf16 (pre-scaled by 1/sqrt(128))
    b_k_f32: torch.Tensor   # [2, 128] fp32 (for exact fp64 DC-shifted D_l tables!)
    b_v: torch.Tensor       # [256] bf16
    w_o: torch.Tensor       # [2048, 2048] bf16
    ln2_w: torch.Tensor     # [2048] bf16
    w_gu: torch.Tensor      # [2048, 22528] bf16 ([up(11264) | gate(11264)])
    w_down: torch.Tensor    # [11264, 2048] bf16


@dataclass
class EO1FoldedWeights:
    """All ``lerobot/eo1-base`` weights cloned into anonymous RAM & algebraically folded in fp64."""

    repo_or_dir: str
    snapshot_dir: str
    # Stage 1: Vision
    pe_w: torch.Tensor          # [608, 1280] fp32 (folded Conv3d + rescale/mean/std)
    pe_b: torch.Tensor          # [1280] fp32
    vis_blocks: List[VisionBlockWeights]
    merger_ln_q: torch.Tensor   # [1280] bf16
    merger_m0_w: torch.Tensor   # [5120, 5120] bf16
    merger_m0_b: torch.Tensor   # [5120] bf16
    merger_m2_w: torch.Tensor   # [5120, 2048] bf16
    merger_m2_b: torch.Tensor   # [2048] bf16
    # Stage 2 & 3 Shared 36L Backbone
    embed_tokens: torch.Tensor  # [151936, 2048] bf16
    layers: List[DecoderLayerWeights]
    final_norm_w: torch.Tensor  # [2048] bf16
    k_biases_f32: torch.Tensor  # [36, 2, 128] fp32
    # State & Flow-Matching Action Head (exact fp64 algebraic folds!)
    state_proj_w: torch.Tensor       # [2048, 32] fp32
    state_proj_b: torch.Tensor       # [2048] fp32
    w_act_in_folded: torch.Tensor    # [32, 2048] bf16 (= (W_in_a @ W_act)^T)
    b_act_in_base_f64: torch.Tensor  # [2048] fp64 (= W_in_a @ b_act + b_in)
    w_time_in_t_f64: torch.Tensor    # [2048, 2048] fp64 (= W_in_t^T, maps time_emb -> [2048])
    w_time_out: torch.Tensor         # [2048, 2048] bf16 (= action_time_mlp_out.weight^T)
    b_time_out: torch.Tensor         # [2048] bf16 (= action_time_mlp_out.bias)
    w_act_out_folded: torch.Tensor   # [2048, 32] bf16 (= (W_out2 @ W_out0)^T)
    b_act_out_folded: torch.Tensor   # [32] fp32 (= W_out2 @ b_out0 + b_out2)

    def __post_init__(self) -> None:
        self._step_bias_cache: Dict[int, torch.Tensor] = {}

    def precompute_step_biases(self, num_steps: int) -> torch.Tensor:
        """Exact fp64->bf16 per-step fused ``action_time_mlp_in`` bias ``[num_steps, 2048]`` bf16.

        Matches ``FlowConvention.NOISE_AT_ONE`` uniform Euler schedule:
          ``dt = -1.0 / num_steps``, ``t_s = 1.0 + s * dt`` for ``s = 0..num_steps-1``.
        """
        n = int(num_steps)
        cached = self._step_bias_cache.get(n)
        if cached is not None:
            return cached
        dt = -1.0 / float(n)
        rows: List[torch.Tensor] = []
        for s in range(n):
            t_s = 1.0 + float(s) * dt
            te = C.create_sinusoidal_time_embedding(t_s, C.L_HIDDEN, C.MIN_PERIOD, C.MAX_PERIOD)  # [2048] fp64
            b_s = (self.b_act_in_base_f64 + te @ self.w_time_in_t_f64).to(torch.bfloat16)
            rows.append(b_s)
        out = torch.stack(rows, dim=0).contiguous()  # [n, 2048] bf16
        self._step_bias_cache[n] = out
        return out


def _fold_patch_embed(conv_w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact fp64 fold of Conv3d(3, 1280, (2,14,14)) + rescale/mean/std -> ``(W [608, 1280], b [1280])`` fp32."""
    w = conv_w.double()  # [1280, 3, 2, 14, 14]
    w_eff = w.sum(dim=2)  # [1280, 3, 14, 14]
    inv = 1.0 / C.RESCALE_FACTOR
    mean = torch.tensor(C.IMAGE_MEAN, dtype=torch.float64)
    std = torch.tensor(C.IMAGE_STD, dtype=torch.float64)
    w_fold = (w_eff / (inv * std).view(1, 3, 1, 1)).reshape(C.V_HIDDEN, C.V_KP_RAW)
    b_fold = -(w_eff.sum(dim=(2, 3)) * (mean / std).view(1, 3)).sum(dim=1)
    w_kn = torch.zeros(C.V_KP * TILE, C.V_HIDDEN, dtype=torch.float32)
    w_kn[: C.V_KP_RAW, :] = w_fold.t().float()
    return w_kn.contiguous(), b_fold.float().contiguous()


def resolve_eo1_snapshot(repo_or_dir: str = C.DEFAULT_REPO, *, local_files_only: bool = False) -> str:
    """Resolve ``lerobot/eo1-base`` snapshot directory containing ``model.safetensors`` & ``tokenizer.json``."""
    p = Path(repo_or_dir)
    if p.is_dir() and (p / "model.safetensors").exists():
        return str(p)
    from huggingface_hub import hf_hub_download

    for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "processor_config.json", "model.safetensors"):
        try:
            got = hf_hub_download(repo_or_dir, fn, local_files_only=local_files_only)
        except Exception:
            if local_files_only:
                raise
            got = hf_hub_download(repo_or_dir, fn, local_files_only=True)
    return str(Path(got).parent)


def load_eo1_weights(
    repo_or_dir: str = C.DEFAULT_REPO,
    *,
    local_files_only: bool = False,
) -> EO1FoldedWeights:
    """Load ``lerobot/eo1-base`` from safetensors (cloning out of mmap!) & algebraically fold in fp64."""
    from safetensors import safe_open

    snap_dir = resolve_eo1_snapshot(repo_or_dir, local_files_only=local_files_only)
    sf_path = os.path.join(snap_dir, "model.safetensors")

    sd: Dict[str, torch.Tensor] = {}
    with safe_open(sf_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            # Clone out of MAP_PRIVATE file mmap immediately (Linux 7.0 + TT-KMD 2.9.0 safety!)
            sd[k] = f.get_tensor(k).clone()

    # -------------------- Stage 1: Vision (Qwen2.5-VL-3B ViT)
    vp = "model.vlm_backbone.model.visual."
    abc_perm, _ = C.make_vision_abc_perm_and_prope()

    def _qk_abc(w_80: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        w_h = w_80.float().reshape(C.V_HEADS, C.V_HD_RAW, *w_80.shape[1:])[:, abc_perm] * scale
        pad = w_h.new_zeros(C.V_HEADS, C.V_HD_PAD - C.V_HD_RAW, *w_80.shape[1:])
        return torch.cat([w_h, pad], dim=1).reshape(C.V_HEADS * C.V_HD_PAD, *w_80.shape[1:])

    def _v_pad(w_80: torch.Tensor) -> torch.Tensor:
        w_h = w_80.float().reshape(C.V_HEADS, C.V_HD_RAW, *w_80.shape[1:])
        pad = w_h.new_zeros(C.V_HEADS, C.V_HD_PAD - C.V_HD_RAW, *w_80.shape[1:])
        return torch.cat([w_h, pad], dim=1).reshape(C.V_HEADS * C.V_HD_PAD, *w_80.shape[1:])

    pe_w, pe_b = _fold_patch_embed(sd.pop(vp + "patch_embed.proj.weight"))
    vis_blocks: List[VisionBlockWeights] = []
    for i in range(C.V_DEPTH):
        p = f"{vp}blocks.{i}."
        qw, kw, vw = sd.pop(p + "attn.qkv.weight").split(C.V_HIDDEN, dim=0)
        qb, kb, vb = sd.pop(p + "attn.qkv.bias").split(C.V_HIDDEN, dim=0)
        w_qkv = torch.cat([_qk_abc(qw, C.V_Q_SCALE), _qk_abc(kw, 1.0), _v_pad(vw)], dim=0).t().to(torch.bfloat16).contiguous()
        b_qkv = torch.cat([_qk_abc(qb, C.V_Q_SCALE), _qk_abc(kb, 1.0), _v_pad(vb)], dim=0).to(torch.bfloat16).contiguous()

        proj_w = sd.pop(p + "attn.proj.weight").float().t().reshape(C.V_HEADS, C.V_HD_RAW, C.V_HIDDEN)
        proj_w = torch.cat([proj_w, proj_w.new_zeros(C.V_HEADS, C.V_HD_PAD - C.V_HD_RAW, C.V_HIDDEN)], dim=1)
        w_proj = proj_w.reshape(C.V_DCTX * TILE, C.V_HIDDEN).to(torch.bfloat16).contiguous()
        b_proj = sd.pop(p + "attn.proj.bias").to(torch.bfloat16).contiguous()

        wg = _pad_last(sd.pop(p + "mlp.gate_proj.weight").float().t(), C.V_MLP_PAD)
        wu = _pad_last(sd.pop(p + "mlp.up_proj.weight").float().t(), C.V_MLP_PAD)
        w_gu = torch.cat([wg, wu], dim=1).to(torch.bfloat16).contiguous()
        b_gate = _pad_last(sd.pop(p + "mlp.gate_proj.bias").float(), C.V_MLP_PAD).to(torch.bfloat16).contiguous()
        b_up = _pad_last(sd.pop(p + "mlp.up_proj.bias").float(), C.V_MLP_PAD).to(torch.bfloat16).contiguous()

        wd_raw = sd.pop(p + "mlp.down_proj.weight").float().t()
        w_down = torch.zeros(C.V_MLP_PAD, C.V_HIDDEN, dtype=torch.bfloat16)
        w_down[: C.V_MLP_RAW, :] = wd_raw.to(torch.bfloat16)
        b_down = sd.pop(p + "mlp.down_proj.bias").to(torch.bfloat16).contiguous()

        vis_blocks.append(
            VisionBlockWeights(
                norm1_w=sd.pop(p + "norm1.weight").to(torch.bfloat16).contiguous(),
                norm2_w=sd.pop(p + "norm2.weight").to(torch.bfloat16).contiguous(),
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

    merger_ln_q = sd.pop(vp + "merger.ln_q.weight").to(torch.bfloat16).contiguous()
    merger_m0_w = sd.pop(vp + "merger.mlp.0.weight").t().to(torch.bfloat16).contiguous()
    merger_m0_b = sd.pop(vp + "merger.mlp.0.bias").to(torch.bfloat16).contiguous()
    merger_m2_w = sd.pop(vp + "merger.mlp.2.weight").t().to(torch.bfloat16).contiguous()
    merger_m2_b = sd.pop(vp + "merger.mlp.2.bias").to(torch.bfloat16).contiguous()

    # -------------------- Stage 2 & 3 Shared 36L Qwen2.5-VL-3B Backbone
    lp = "model.vlm_backbone.model.language_model."
    embed_tokens = sd.pop(lp + "embed_tokens.weight").to(torch.bfloat16).contiguous()
    final_norm_w = sd.pop(lp + "norm.weight").to(torch.bfloat16).contiguous()

    layers: List[DecoderLayerWeights] = []
    kb_list: List[torch.Tensor] = []
    for l in range(C.L_DEPTH):
        p = f"{lp}layers.{l}."
        ln1_w = sd.pop(p + "input_layernorm.weight").to(torch.bfloat16).contiguous()
        wq = sd.pop(p + "self_attn.q_proj.weight").float().t() * C.L_Q_SCALE  # [2048, 2048]
        bq = (sd.pop(p + "self_attn.q_proj.bias").float() * C.L_Q_SCALE).to(torch.bfloat16).contiguous()
        wk = sd.pop(p + "self_attn.k_proj.weight").float().t()  # [2048, 256]
        bk = sd.pop(p + "self_attn.k_proj.bias").float().reshape(C.L_HKV, C.L_HD_RAW).contiguous()
        wv = sd.pop(p + "self_attn.v_proj.weight").float().t()  # [2048, 256]
        bv = sd.pop(p + "self_attn.v_proj.bias").to(torch.bfloat16).contiguous()
        w_qkv = torch.cat([wq, wk, wv], dim=1).to(torch.bfloat16).contiguous()  # [2048, 2560]

        w_o = sd.pop(p + "self_attn.o_proj.weight").t().to(torch.bfloat16).contiguous()
        ln2_w = sd.pop(p + "post_attention_layernorm.weight").to(torch.bfloat16).contiguous()

        wu = _pad_last(sd.pop(p + "mlp.up_proj.weight").float().t(), C.L_MLP_PAD)    # [2048, 11264]
        wg = _pad_last(sd.pop(p + "mlp.gate_proj.weight").float().t(), C.L_MLP_PAD)  # [2048, 11264]
        w_gu = torch.cat([wu, wg], dim=1).to(torch.bfloat16).contiguous()            # [2048, 22528]
        wd_raw = sd.pop(p + "mlp.down_proj.weight").t().to(torch.bfloat16)
        w_down = torch.zeros(C.L_MLP_PAD, C.L_HIDDEN, dtype=torch.bfloat16)
        w_down[: C.L_MLP_RAW, :] = wd_raw

        kb_list.append(bk)
        layers.append(
            DecoderLayerWeights(
                ln1_w=ln1_w,
                w_qkv=w_qkv,
                b_q=bq,
                b_k_f32=bk,
                b_v=bv,
                w_o=w_o,
                ln2_w=ln2_w,
                w_gu=w_gu,
                w_down=w_down.contiguous(),
            )
        )
    k_biases_f32 = torch.stack(kb_list, dim=0).contiguous()  # [36, 2, 128]

    # -------------------- State & Flow-Matching Action Head (Exact fp64 Algebraic Folds!)
    state_proj_w = sd.pop("model.state_proj.weight").float().contiguous()
    state_proj_b = sd.pop("model.state_proj.bias").float().contiguous()

    Wa = sd.pop("model.action_in_proj.weight").double()       # [2048, 32]
    ba = sd.pop("model.action_in_proj.bias").double()         # [2048]
    Win = sd.pop("model.action_time_mlp_in.weight").double()  # [2048, 4096]
    bin_ = sd.pop("model.action_time_mlp_in.bias").double()   # [2048]
    Wina, Wint = Win[:, : C.L_HIDDEN], Win[:, C.L_HIDDEN :]
    w_act_in_folded = (Wina @ Wa).t().to(torch.bfloat16).contiguous()  # [32, 2048]
    b_act_in_base_f64 = (Wina @ ba + bin_).contiguous()                # [2048] fp64
    w_time_in_t_f64 = Wint.t().contiguous()                            # [2048, 2048] fp64

    w_time_out = sd.pop("model.action_time_mlp_out.weight").t().to(torch.bfloat16).contiguous()  # [2048, 2048]
    b_time_out = sd.pop("model.action_time_mlp_out.bias").to(torch.bfloat16).contiguous()        # [2048]

    # Exact fp64 fold of 2-layer linear action_out_proj (ACT2FN["linear"] is Identity!)
    W0 = sd.pop("model.action_out_proj.0.weight").double()  # [2048, 2048]
    b0 = sd.pop("model.action_out_proj.0.bias").double()    # [2048]
    W2 = sd.pop("model.action_out_proj.2.weight").double()  # [32, 2048]
    b2 = sd.pop("model.action_out_proj.2.bias").double()    # [32]
    w_act_out_folded = (W2 @ W0).t().to(torch.bfloat16).contiguous()  # [2048, 32]
    b_act_out_folded = (W2 @ b0 + b2).float().contiguous()            # [32] fp32
    sd.clear()

    return EO1FoldedWeights(
        repo_or_dir=str(repo_or_dir),
        snapshot_dir=snap_dir,
        pe_w=pe_w,
        pe_b=pe_b,
        vis_blocks=vis_blocks,
        merger_ln_q=merger_ln_q,
        merger_m0_w=merger_m0_w,
        merger_m0_b=merger_m0_b,
        merger_m2_w=merger_m2_w,
        merger_m2_b=merger_m2_b,
        embed_tokens=embed_tokens,
        layers=layers,
        final_norm_w=final_norm_w,
        k_biases_f32=k_biases_f32,
        state_proj_w=state_proj_w,
        state_proj_b=state_proj_b,
        w_act_in_folded=w_act_in_folded,
        b_act_in_base_f64=b_act_in_base_f64,
        w_time_in_t_f64=w_time_in_t_f64,
        w_time_out=w_time_out,
        b_time_out=b_time_out,
        w_act_out_folded=w_act_out_folded,
        b_act_out_folded=b_act_out_folded,
    )
