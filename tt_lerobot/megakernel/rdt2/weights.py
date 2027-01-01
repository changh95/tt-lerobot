"""RDT2-FM weight loader, exact algebraic folding, and 8-bank Blackhole bfp8 arena packers.

Linux 7.0 + TT-KMD 2.9.0 safety: every tensor loaded from safetensors shards is cloned out of
the file mmap into anonymous RAM so ``ttnn.from_torch`` never pins a >32 MiB ``MAP_PRIVATE`` mmap.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from tt_lerobot.megakernel.common import N_DRAM_BANKS, TILE
from . import config as C

VLM_PREFIXES = ("visual.", "model.embed_tokens.") + tuple(f"model.layers.{i}." for i in range(C.L_KV_LAYERS))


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

    Never hardcodes DRAM NOC coordinates — works identically on chips 0/1/3 (``east_x=6`` or ``7``)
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
    """Proportional West-half group count so West and East columns have uniform max load."""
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
    """Pack matmul ops into a single 50/50 West/East bank-local 8-bank arena ``[8, T_per_bank, 32, 32]``.

    Each op spec is ``(w_kn [K, N], ng, piece, ct, col_fn_or_None)``, with optional ``sub = subs[idx]``
    (consecutive sub-blocks per atomic unit ``p``: e.g. ``sub=3`` for Vision QKV head units, ``sub=2`` for GU pairs).
    For column ``x``:
      - West (``x < east_x``) reads ONLY ``west_banks[(lx + j) & 3]`` at slot ``col_slot0[x] + (j >> 2)``.
      - East (``x >= east_x``) reads ONLY ``east_banks[(lx + j) & 3]`` at slot ``col_slot0[x] + (j >> 2)``.
    Returns ``(arena [8, T_total, 32, 32], op_tile_offsets)``.
    """
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    op_tile_offsets: List[int] = []
    cur_tiles = 0

    for idx, (w_kn, ng, piece, ct, col_fn) in enumerate(ops_spec):
        sub = int(subs[idx]) if subs is not None else 1
        op_tile_offsets.append(cur_tiles)
        wt = w_tiles(w_kn.to(dtype))  # [Kt, Nt, 32, 32]
        kt, nt = wt.shape[0], wt.shape[1]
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


def pack_we_banklocal_8bank_arena_kouter(
    w_kn: torch.Tensor,
    *,
    ng: int,
    piece: int,
    ct: int,
    ncol: int,
    east_x: int,
    west_banks: Tuple[int, ...],
    east_banks: Tuple[int, ...],
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Pack a single op in **K-outer, p-inner** page order (for L1-streaming W_DOWN!).

    For each K-piece ``q in 0..nq-1`` and each local output quad ``pi in 0..np_x-1``:
    ``j = q * np_x + pi`` -> bank ``banks[(lx + j) & 3]``, slot ``col_slot0[x] + (j >> 2)``.
    """
    wt = w_tiles(w_kn.to(dtype))
    kt, nt = wt.shape[0], wt.shape[1]
    assert kt % piece == 0 and nt == ng * ct, (kt, nt, ng, piece, ct)
    nq = kt // piece
    pt = ct * piece

    w_slots = 0
    e_slots = 0
    col_slot0 = [0] * ncol
    for x in range(ncol):
        _, np_x = split_we(ng, x, ncol, east_x)
        n_sl = (np_x * nq + 3) // 4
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
        for q in range(nq):
            k0 = q * piece
            k1 = k0 + piece
            for pi in range(np_x):
                p = p0 + pi
                b = banks[(lx + j) & 3]
                sl = sl0 + (j >> 2)
                for t in range(ct):
                    region[b, sl, t::ct] = wt[k0:k1, ct * p + t]
                j += 1
    return region.reshape(N_DRAM_BANKS, -1, TILE, TILE)


# ------------------------------------------------------------------ Weight containers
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
    ln1_w: torch.Tensor                 # [3584] bf16
    w_qkv: torch.Tensor                 # [3584, 4608] (layers 0..12) or [3584, 1024] (layer 13)
    b_q: Optional[torch.Tensor]         # [3584] bf16 (pre-scaled by 1/sqrt(128)) or None on layer 13
    b_k_f32: torch.Tensor               # [4, 128] fp32 (for exact T_l / D_l RoPE tables!)
    b_v: torch.Tensor                   # [512] bf16
    ln2_w: Optional[torch.Tensor]       # [3584] bf16 (None on layer 13)
    w_o: Optional[torch.Tensor]         # [3584, 3584] bf16
    w_gu: Optional[torch.Tensor]        # [3584, 38016] bf16 ([up(19008) | gate(19008)], padded 18944->19008)
    w_down: Optional[torch.Tensor]      # [19008, 3584] bf16


@dataclass
class ExpertBlockWeights:
    w_qkv: torch.Tensor           # [1024, 2048] bf16 ([Q(1024) | K(512) | V(512)])
    norm_q_scaled: torch.Tensor   # [128] bf16 (= attn.norm_q.weight * 1/sqrt(128))
    norm_k: torch.Tensor          # [128] bf16 (= attn.norm_k.weight)
    w_wo: torch.Tensor            # [1024, 1024] bf16
    w_cq: torch.Tensor            # [1024, 1024] bf16
    cnorm_q_scaled: torch.Tensor  # [128] bf16 (= cross_attn.norm_q.weight * 1/sqrt(128))
    w_cwo: torch.Tensor           # [1024, 1024] bf16
    w_w13: torch.Tensor           # [1024, 5632] bf16 ([w1_gate(2816) | w3_up(2816)])
    w_w2: torch.Tensor            # [2816, 1024] bf16


@dataclass
class RDT2FoldedWeights:
    """All RDT2-FM weights loaded into anonymous host RAM & algebraically folded."""

    weight_paths: Dict[str, str]
    # Stage 1: Vision
    pe_w: torch.Tensor          # [608, 1280] fp32 (folded Conv3d + rescale/mean/std)
    pe_b: torch.Tensor          # [1280] fp32
    vis_blocks: List[VisionBlockWeights]
    merger_ln_q: torch.Tensor   # [1280] bf16
    merger_m0_w: torch.Tensor   # [5120, 5120] bf16
    merger_m0_b: torch.Tensor   # [5120] bf16
    merger_m2_w: torch.Tensor   # [5120, 3584] bf16
    merger_m2_b: torch.Tensor   # [3584] bf16
    # Stage 2: Prefix
    embed_tokens: torch.Tensor  # [152064, 3584] bf16
    prefix_layers: List[PrefixLayerWeights]
    # Stage 3: Expert
    act_w0: torch.Tensor        # [32, 1024] bf16
    act_b0: torch.Tensor        # [1024] bf16
    act_w1: torch.Tensor        # [1024, 1024] bf16
    act_b1: torch.Tensor        # [1024] bf16
    act_w2: torch.Tensor        # [1024, 1024] bf16
    act_b2: torch.Tensor        # [1024] bf16
    c_pos_reg: torch.Tensor     # [32, 1024] fp32 ([pos[:24]; reg + pos[24:28]; 0])
    expert_blocks: List[ExpertBlockWeights]
    fc1_w: torch.Tensor         # [1024, 4096] bf16
    fc1_b: torch.Tensor         # [4096] bf16
    fc2_w: torch.Tensor         # [4096, 32] bf16
    fc2_b: torch.Tensor         # [32] fp32
    # Expert host-side AdaLN / state / timestep parameters (exact fp32!)
    state_w0: torch.Tensor
    state_b0: torch.Tensor
    state_w1: torch.Tensor
    state_b1: torch.Tensor
    state_w2: torch.Tensor
    state_b2_plus_pos: torch.Tensor  # state_adaptor.4.bias + model.state_pos_emb
    t_w0: torch.Tensor
    t_b0: torch.Tensor
    t_w1: torch.Tensor
    t_b1: torch.Tensor
    # Packed AdaLN weights [128, 1024] for time-half, [128, 1024] for state-half, [128, 1024] bias, [128, 1024] norm_scale_mask
    ada_w_time: torch.Tensor    # [128 * 1024, 1024] fp32 -> reshaped [128, 1024, 1024]
    ada_w_state: torch.Tensor   # [128 * 1024, 1024] bf16 (fast CPU matvec when state changes!)
    ada_b: torch.Tensor         # [128, 1024] fp32
    ada_norm_w: torch.Tensor    # [128, 1024] fp32 (norm_w on gamma slots, 1.0 on shift/gate slots)
    ada_is_gamma: torch.Tensor  # [128] bool
    # Normalizer
    action_scale: torch.Tensor   # [action_dim] fp32
    action_offset: torch.Tensor  # [action_dim] fp32
    action_dim: int = C.E_ACTION_DIM
    state_dim: int = C.E_STATE_DIM

    def __post_init__(self) -> None:
        self._time_cache: Dict[int, torch.Tensor] = {}
        self._state_cache: Dict[bytes, torch.Tensor] = {}

    def _time_part(self, num_steps: int) -> torch.Tensor:
        """Exact fp32 time-half of all 128 AdaLN vectors (with bias & norm weights folded) -> ``[N, 128, 1024]``."""
        cached = self._time_cache.get(num_steps)
        if cached is not None:
            return cached
        half = C.E_FREQ_DIM // 2
        freqs = torch.exp(-math.log(C.E_MAX_PERIOD) * torch.arange(half, dtype=torch.float32) / float(half))
        # Exact official Euler timestep accumulation: t += 1/N in float32
        ts_list = []
        t = 0.0
        step = 1.0 / float(num_steps)
        for _ in range(num_steps):
            ts_list.append(t)
            t = float(np.float32(t) + np.float32(step))
        ts = torch.tensor(ts_list, dtype=torch.float32)
        args = ts[:, None] * freqs[None, :]
        sinus = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # [N, 256]
        te = F.linear(F.silu(F.linear(sinus, self.t_w0, self.t_b0)), self.t_w1, self.t_b1)  # [N, 1024]
        st = F.silu(te)  # [N, 1024]
        # [N, 1024] @ [1024, 128*1024] -> [N, 128, 1024]
        out = (st @ self.ada_w_time.reshape(-1, C.E_HIDDEN).t()).reshape(num_steps, C.E_MOD_VECS_PER_STEP, C.E_HIDDEN)
        out = out + self.ada_b[None]
        # Fold RMSNorm weight: gamma_T = norm_w * (1 + scale_T); shift_T = shift_T; gate_T = gate_T
        out[:, self.ada_is_gamma, :] = (out[:, self.ada_is_gamma, :] + 1.0) * self.ada_norm_w[None, self.ada_is_gamma, :]
        out = out.contiguous()
        self._time_cache[num_steps] = out
        return out

    def _state_part(self, state: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Exact fp32 state-half of all 128 AdaLN vectors (with norm weights folded) -> ``[128, 1024]``."""
        arr = np.asarray(state, dtype=np.float32).reshape(self.state_dim)
        key = arr.tobytes()
        cached = self._state_cache.get(key)
        if cached is not None:
            return cached
        x = torch.from_numpy(arr.copy()).unsqueeze(0)  # [1, state_dim]
        h = F.silu(F.linear(x, self.state_w0, self.state_b0))
        h = F.silu(F.linear(h, self.state_w1, self.state_b1))
        s = F.linear(h, self.state_w2, self.state_b2_plus_pos)  # [1, 1024]
        ss = F.silu(s).float()
        out = (ss @ self.ada_w_state.t()).reshape(C.E_MOD_VECS_PER_STEP, C.E_HIDDEN)
        out[self.ada_is_gamma] = out[self.ada_is_gamma] * self.ada_norm_w[self.ada_is_gamma]
        out = out.contiguous()
        if len(self._state_cache) >= 32:
            self._state_cache.clear()
        self._state_cache[key] = out
        return out

    def precompute_mod_table(self, state: np.ndarray | torch.Tensor, num_steps: int) -> torch.Tensor:
        """Return exact fp32 ``[num_steps, 128, 1024]`` combined ``T + S`` modulation table.

        Slot layout per block ``i in 0..13`` (9 slots, base ``i * 9``):
          ``[beta_a, gamma_a, gate_a, beta_c, gamma_c, gate_c, beta_m, gamma_m, gate_m]``
        Final layer (slots ``126, 127``): ``[beta_f, gamma_f]``.
        """
        return (self._time_part(num_steps) + self._state_part(state)[None]).contiguous()


# ------------------------------------------------------------------ Resolution & loading
def _hub_file(repo: str, filename: str, revision: str, local_files_only: bool) -> str:
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo, filename, revision=revision, local_files_only=local_files_only)
    except Exception:
        if local_files_only:
            raise
        return hf_hub_download(repo, filename, revision=revision, local_files_only=True)


def resolve_rdt2_weights(
    *,
    weights_dirs: Optional[Mapping[str, str]] = None,
    normalizer_file: Optional[str] = None,
    local_files_only: bool = False,
) -> Dict[str, str]:
    """Resolve pinned RDT2-FM (or compatible fine-tune) weight directories (no device access)."""
    wdirs = dict(weights_dirs or {})
    norm_fname = normalizer_file or os.environ.get("RDT2_NORMALIZER_FILE") or C.NORMALIZER_FILE
    specs = {
        "vlm": (C.VLM_REPO, C.VLM_REVISION, "RDT2_VLM_DIR", ["config.json", "model.safetensors.index.json"]),
        "expert": (C.EXPERT_REPO, C.EXPERT_REVISION, "RDT2_EXPERT_DIR", ["config.json", "pytorch_model.bin"]),
        "normalizer": (C.NORMALIZER_REPO, C.NORMALIZER_REVISION, "RDT2_NORMALIZER_DIR", [norm_fname]),
        "processor": (C.PROCESSOR_REPO, C.PROCESSOR_REVISION, "RDT2_PROCESSOR_DIR", ["tokenizer.json"]),
    }
    out: Dict[str, str] = {}
    for role, (repo, rev, env_key, files) in specs.items():
        local = wdirs.get(role) or os.environ.get(env_key)
        if local:
            out[role] = str(Path(local))
            continue
        first = _hub_file(repo, files[0], rev, local_files_only)
        pdir = str(Path(first).parent)
        needed = list(files[1:])
        if role == "vlm":
            idx_path = _hub_file(repo, "model.safetensors.index.json", rev, local_files_only)
            wm = json.loads(Path(idx_path).read_text())["weight_map"]
            shards = sorted({fn for k, fn in wm.items() if k.startswith(VLM_PREFIXES)})
            needed = shards
        for fn in needed:
            _hub_file(repo, fn, rev, local_files_only)
        out[role] = pdir

    norm_entry = Path(out["normalizer"])
    if norm_entry.is_file():
        out["normalizer_path"] = str(norm_entry)
        out["normalizer"] = str(norm_entry.parent)
    elif (norm_entry / norm_fname).is_file():
        out["normalizer_path"] = str(norm_entry / norm_fname)
    else:
        pts = sorted(norm_entry.glob("*.pt"))
        if len(pts) == 1:
            out["normalizer_path"] = str(pts[0])
        else:
            out["normalizer_path"] = str(norm_entry / norm_fname)
    return out


def _fold_patch_embed(conv_w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact fp64 fold of Conv3d(3, 1280, (2,14,14)) + rescale/mean/std -> ``(W [608, 1280], b [1280])`` fp32."""
    w = conv_w.double()  # [1280, 3, 2, 14, 14]
    w_eff = w.sum(dim=2)  # [1280, 3, 14, 14] (identical duplicated temporal frames)
    inv = 1.0 / C.RESCALE_FACTOR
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
    pad = [0, target - t.shape[-1]]
    return F.pad(t, pad)


def load_rdt2_weights(
    *,
    weights_dirs: Optional[Mapping[str, str]] = None,
    normalizer_file: Optional[str] = None,
    local_files_only: bool = False,
) -> RDT2FoldedWeights:
    """Load, clone out of mmap, and algebraically fold all active RDT2-FM weights."""
    from safetensors import safe_open

    paths = resolve_rdt2_weights(
        weights_dirs=weights_dirs, normalizer_file=normalizer_file, local_files_only=local_files_only
    )
    vlm_dir = Path(paths["vlm"])
    wm: Dict[str, str] = json.loads((vlm_dir / "model.safetensors.index.json").read_text())["weight_map"]

    # Load only needed VLM tensors, immediately cloning out of file mmap!
    by_shard: Dict[str, List[str]] = {}
    for k, fn in wm.items():
        if k.startswith(VLM_PREFIXES):
            by_shard.setdefault(fn, []).append(k)
    vlm_sd: Dict[str, torch.Tensor] = {}
    for fn, keys in by_shard.items():
        with safe_open(str(vlm_dir / fn), framework="pt", device="cpu") as f:
            for k in keys:
                vlm_sd[k] = f.get_tensor(k).clone()

    # Stage 1: Vision weights
    vgeom = C.build_vision_geometry()
    abc_perm: torch.Tensor = vgeom["abc_perm"]  # [80]

    def _qk_abc(w_80: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        # w_80: [16*80, ...] -> [16*96, ...] in A|B|C layout
        w_h = w_80.float().reshape(C.V_HEADS, C.V_HD_RAW, *w_80.shape[1:])[:, abc_perm] * scale
        pad = w_h.new_zeros(C.V_HEADS, C.V_HD_PAD - C.V_HD_RAW, *w_80.shape[1:])
        return torch.cat([w_h, pad], dim=1).reshape(C.V_HEADS * C.V_HD_PAD, *w_80.shape[1:])

    def _v_pad(w_80: torch.Tensor) -> torch.Tensor:
        w_h = w_80.float().reshape(C.V_HEADS, C.V_HD_RAW, *w_80.shape[1:])
        pad = w_h.new_zeros(C.V_HEADS, C.V_HD_PAD - C.V_HD_RAW, *w_80.shape[1:])
        return torch.cat([w_h, pad], dim=1).reshape(C.V_HEADS * C.V_HD_PAD, *w_80.shape[1:])

    pe_w, pe_b = _fold_patch_embed(vlm_sd.pop("visual.patch_embed.proj.weight"))
    vis_blocks: List[VisionBlockWeights] = []
    for i in range(C.V_DEPTH):
        p = f"visual.blocks.{i}."
        qw, kw, vw = vlm_sd.pop(p + "attn.qkv.weight").split(C.V_HIDDEN, dim=0)
        qb, kb, vb = vlm_sd.pop(p + "attn.qkv.bias").split(C.V_HIDDEN, dim=0)
        w_qkv = torch.cat([_qk_abc(qw, C.V_Q_SCALE), _qk_abc(kw, 1.0), _v_pad(vw)], dim=0).t().to(torch.bfloat16).contiguous()
        b_qkv = torch.cat([_qk_abc(qb, C.V_Q_SCALE), _qk_abc(kb, 1.0), _v_pad(vb)], dim=0).to(torch.bfloat16).contiguous()

        proj_w = vlm_sd.pop(p + "attn.proj.weight").float().t().reshape(C.V_HEADS, C.V_HD_RAW, C.V_HIDDEN)
        proj_w = torch.cat([proj_w, proj_w.new_zeros(C.V_HEADS, C.V_HD_PAD - C.V_HD_RAW, C.V_HIDDEN)], dim=1)
        w_proj = proj_w.reshape(C.V_DCTX * TILE, C.V_HIDDEN).to(torch.bfloat16).contiguous()
        b_proj = vlm_sd.pop(p + "attn.proj.bias").to(torch.bfloat16).contiguous()

        wg = _pad_last(vlm_sd.pop(p + "mlp.gate_proj.weight").float().t(), C.V_MLP_PAD)  # [1280, 3520]
        wu = _pad_last(vlm_sd.pop(p + "mlp.up_proj.weight").float().t(), C.V_MLP_PAD)    # [1280, 3520]
        w_gu = torch.cat([wg, wu], dim=1).to(torch.bfloat16).contiguous()                # [1280, 7040]
        b_gate = _pad_last(vlm_sd.pop(p + "mlp.gate_proj.bias").float(), C.V_MLP_PAD).to(torch.bfloat16).contiguous()
        b_up = _pad_last(vlm_sd.pop(p + "mlp.up_proj.bias").float(), C.V_MLP_PAD).to(torch.bfloat16).contiguous()

        wd_raw = vlm_sd.pop(p + "mlp.down_proj.weight").float().t()  # [3420, 1280]
        w_down = torch.zeros(C.V_MLP_PAD, C.V_HIDDEN, dtype=torch.bfloat16)
        w_down[: C.V_MLP_RAW, :] = wd_raw.to(torch.bfloat16)
        b_down = vlm_sd.pop(p + "mlp.down_proj.bias").to(torch.bfloat16).contiguous()

        vis_blocks.append(
            VisionBlockWeights(
                norm1_w=vlm_sd.pop(p + "norm1.weight").to(torch.bfloat16).contiguous(),
                norm2_w=vlm_sd.pop(p + "norm2.weight").to(torch.bfloat16).contiguous(),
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

    merger_ln_q = vlm_sd.pop("visual.merger.ln_q.weight").to(torch.bfloat16).contiguous()
    merger_m0_w = vlm_sd.pop("visual.merger.mlp.0.weight").t().to(torch.bfloat16).contiguous()
    merger_m0_b = vlm_sd.pop("visual.merger.mlp.0.bias").to(torch.bfloat16).contiguous()
    merger_m2_w = vlm_sd.pop("visual.merger.mlp.2.weight").t().to(torch.bfloat16).contiguous()
    merger_m2_b = vlm_sd.pop("visual.merger.mlp.2.bias").to(torch.bfloat16).contiguous()

    # Stage 2: Prefix weights (13 full layers + Layer 13 K/V)
    embed_tokens = vlm_sd.pop("model.embed_tokens.weight").to(torch.bfloat16).contiguous()
    prefix_layers: List[PrefixLayerWeights] = []
    for l in range(C.L_KV_LAYERS):
        p = f"model.layers.{l}."
        ln1_w = vlm_sd.pop(p + "input_layernorm.weight").to(torch.bfloat16).contiguous()
        wk = vlm_sd.pop(p + "self_attn.k_proj.weight").float().t()  # [3584, 512]
        bk = vlm_sd.pop(p + "self_attn.k_proj.bias").float().reshape(C.L_HKV, C.L_HD_RAW).contiguous()
        wv = vlm_sd.pop(p + "self_attn.v_proj.weight").float().t()  # [3584, 512]
        bv = vlm_sd.pop(p + "self_attn.v_proj.bias").to(torch.bfloat16).contiguous()

        if l < C.L_FULL_LAYERS:
            wq = vlm_sd.pop(p + "self_attn.q_proj.weight").float().t() * C.L_Q_SCALE  # [3584, 3584]
            bq = (vlm_sd.pop(p + "self_attn.q_proj.bias").float() * C.L_Q_SCALE).to(torch.bfloat16).contiguous()
            w_qkv = torch.cat([wq, wk, wv], dim=1).to(torch.bfloat16).contiguous()  # [3584, 4608]
            w_o = vlm_sd.pop(p + "self_attn.o_proj.weight").t().to(torch.bfloat16).contiguous()
            ln2_w = vlm_sd.pop(p + "post_attention_layernorm.weight").to(torch.bfloat16).contiguous()
            wu = _pad_last(vlm_sd.pop(p + "mlp.up_proj.weight").float().t(), C.L_MLP_PAD)    # [3584, 19008]
            wg = _pad_last(vlm_sd.pop(p + "mlp.gate_proj.weight").float().t(), C.L_MLP_PAD)  # [3584, 19008]
            w_gu = torch.cat([wu, wg], dim=1).to(torch.bfloat16).contiguous()                # [3584, 38016]
            wd_raw = vlm_sd.pop(p + "mlp.down_proj.weight").t().to(torch.bfloat16)
            w_down = torch.zeros(C.L_MLP_PAD, C.L_HIDDEN, dtype=torch.bfloat16)
            w_down[: C.L_MLP_RAW, :] = wd_raw
            prefix_layers.append(
                PrefixLayerWeights(
                    ln1_w=ln1_w, w_qkv=w_qkv, b_q=bq, b_k_f32=bk, b_v=bv,
                    ln2_w=ln2_w, w_o=w_o, w_gu=w_gu, w_down=w_down.contiguous(),
                )
            )
        else:
            w_kv = torch.cat([wk, wv], dim=1).to(torch.bfloat16).contiguous()  # [3584, 1024]
            prefix_layers.append(
                PrefixLayerWeights(
                    ln1_w=ln1_w, w_qkv=w_kv, b_q=None, b_k_f32=bk, b_v=bv,
                    ln2_w=None, w_o=None, w_gu=None, w_down=None,
                )
            )
    vlm_sd.clear()

    # Stage 3: Expert weights (supports variable action_dim / state_dim <= 32, e.g. 20 UMI or 14 RoboTwin!)
    exp_entry = Path(paths["expert"])
    if exp_entry.is_file():
        exp_bin = exp_entry
    elif (exp_entry / "pytorch_model.bin").is_file():
        exp_bin = exp_entry / "pytorch_model.bin"
    elif (exp_entry / "fm" / "pytorch_model.bin").is_file():
        exp_bin = exp_entry / "fm" / "pytorch_model.bin"
    else:
        exp_bin = exp_entry / "pytorch_model.bin"
    exp_sd: Dict[str, torch.Tensor] = torch.load(str(exp_bin), map_location="cpu", weights_only=True)

    action_dim = int(exp_sd["act_adaptor.0.weight"].shape[1])
    state_dim = int(exp_sd["state_adaptor.0.weight"].shape[1])
    if not 1 <= action_dim <= TILE:
        raise ValueError(f"Unsupported expert action_dim={action_dim} (must be 1..{TILE})")
    if not 1 <= state_dim <= TILE:
        raise ValueError(f"Unsupported expert state_dim={state_dim} (must be 1..{TILE})")
    fc2_out_dim = int(exp_sd["model.final_layer.ffn.fc2.weight"].shape[0])
    if fc2_out_dim != action_dim:
        raise ValueError(f"Expert fc2 out_features ({fc2_out_dim}) != act_adaptor in_features ({action_dim})")

    act_w0 = torch.zeros(TILE, C.E_HIDDEN, dtype=torch.bfloat16)
    act_w0[:action_dim, :] = exp_sd["act_adaptor.0.weight"].t().to(torch.bfloat16)
    act_b0 = exp_sd["act_adaptor.0.bias"].to(torch.bfloat16).contiguous()
    act_w1 = exp_sd["act_adaptor.2.weight"].t().to(torch.bfloat16).contiguous()
    act_b1 = exp_sd["act_adaptor.2.bias"].to(torch.bfloat16).contiguous()
    act_w2 = exp_sd["act_adaptor.4.weight"].t().to(torch.bfloat16).contiguous()
    act_b2 = exp_sd["act_adaptor.4.bias"].to(torch.bfloat16).contiguous()

    c_pos_reg = torch.zeros(TILE, C.E_HIDDEN, dtype=torch.float32)
    pos = exp_sd["model.x_pos_emb"].float()[0]  # [28, 1024]
    c_pos_reg[: C.E_HORIZON] = pos[: C.E_HORIZON]
    c_pos_reg[C.E_HORIZON : C.E_TOKENS] = exp_sd["model.register_tokens"].float()[0] + pos[C.E_HORIZON :]

    expert_blocks: List[ExpertBlockWeights] = []
    ada_wt_list, ada_ws_list, ada_b_list, ada_nw_list, ada_ig_list = [], [], [], [], []
    for i in range(C.E_DEPTH):
        p = f"model.blocks.{i}."
        wkv_raw = exp_sd[p + "attn.wkv.weight"].float().view(C.E_HKV, C.E_HD_RAW, 2, C.E_HIDDEN)
        wk = wkv_raw[:, :, 0].reshape(C.E_HKV * C.E_HD_RAW, C.E_HIDDEN)
        wv = wkv_raw[:, :, 1].reshape(C.E_HKV * C.E_HD_RAW, C.E_HIDDEN)
        wq = exp_sd[p + "attn.wq.weight"].float()
        w_qkv = torch.cat([wq, wk, wv], dim=0).t().to(torch.bfloat16).contiguous()  # [1024, 2048]
        # Scale norm_q.weight by 1/sqrt(128) (RMSNorm is scale-invariant on input!)
        nq_sc = (exp_sd[p + "attn.norm_q.weight"].float() * C.E_Q_SCALE).to(torch.bfloat16).contiguous()
        nk = exp_sd[p + "attn.norm_k.weight"].to(torch.bfloat16).contiguous()
        w_wo = exp_sd[p + "attn.wo.weight"].t().to(torch.bfloat16).contiguous()

        w_cq = exp_sd[p + "cross_attn.wq.weight"].t().to(torch.bfloat16).contiguous()
        cnq_sc = (exp_sd[p + "cross_attn.norm_q.weight"].float() * C.E_Q_SCALE).to(torch.bfloat16).contiguous()
        w_cwo = exp_sd[p + "cross_attn.wo.weight"].t().to(torch.bfloat16).contiguous()

        w1 = exp_sd[p + "ffn.w1.weight"].t().to(torch.bfloat16)  # gate [1024, 2816]
        w3 = exp_sd[p + "ffn.w3.weight"].t().to(torch.bfloat16)  # up   [1024, 2816]
        w_w13 = torch.cat([w1, w3], dim=1).contiguous()          # [1024, 5632]
        w_w2 = exp_sd[p + "ffn.w2.weight"].t().to(torch.bfloat16).contiguous()

        expert_blocks.append(
            ExpertBlockWeights(
                w_qkv=w_qkv, norm_q_scaled=nq_sc, norm_k=nk, w_wo=w_wo,
                w_cq=w_cq, cnorm_q_scaled=cnq_sc, w_cwo=w_cwo, w_w13=w_w13, w_w2=w_w2,
            )
        )

        # AdaLN modulation weights [9 * 1024, 2048]
        W_ada = exp_sd[p + "adaLN_modulation.1.weight"].float().reshape(9, C.E_HIDDEN, 2 * C.E_HIDDEN)
        b_ada = exp_sd[p + "adaLN_modulation.1.bias"].float().reshape(9, C.E_HIDDEN)
        norms = [
            exp_sd[p + "attn_norm.weight"].float(),
            exp_sd[p + "cross_norm.weight"].float(),
            exp_sd[p + "ffn_norm.weight"].float(),
        ]
        ones = torch.ones(C.E_HIDDEN, dtype=torch.float32)
        for j in range(3):
            # shift (beta), scale (gamma), gate
            ada_wt_list.extend([W_ada[3 * j, :, : C.E_HIDDEN], W_ada[3 * j + 1, :, : C.E_HIDDEN], W_ada[3 * j + 2, :, : C.E_HIDDEN]])
            ada_ws_list.extend([W_ada[3 * j, :, C.E_HIDDEN :], W_ada[3 * j + 1, :, C.E_HIDDEN :], W_ada[3 * j + 2, :, C.E_HIDDEN :]])
            ada_b_list.extend([b_ada[3 * j], b_ada[3 * j + 1], b_ada[3 * j + 2]])
            ada_nw_list.extend([ones, norms[j], ones])
            ada_ig_list.extend([False, True, False])

    # Final layer AdaLN (shift, scale)
    Wf_ada = exp_sd["model.final_layer.adaLN_modulation.1.weight"].float().reshape(2, C.E_HIDDEN, 2 * C.E_HIDDEN)
    bf_ada = exp_sd["model.final_layer.adaLN_modulation.1.bias"].float().reshape(2, C.E_HIDDEN)
    fnorm = exp_sd["model.final_layer.ffn_norm.weight"].float()
    ones = torch.ones(C.E_HIDDEN, dtype=torch.float32)
    ada_wt_list.extend([Wf_ada[0, :, : C.E_HIDDEN], Wf_ada[1, :, : C.E_HIDDEN]])
    ada_ws_list.extend([Wf_ada[0, :, C.E_HIDDEN :], Wf_ada[1, :, C.E_HIDDEN :]])
    ada_b_list.extend([bf_ada[0], bf_ada[1]])
    ada_nw_list.extend([ones, fnorm])
    ada_ig_list.extend([False, True])

    fc1_w = exp_sd["model.final_layer.ffn.fc1.weight"].t().to(torch.bfloat16).contiguous()
    fc1_b = exp_sd["model.final_layer.ffn.fc1.bias"].to(torch.bfloat16).contiguous()
    fc2_w = torch.zeros(C.E_FINAL_MLP, TILE, dtype=torch.bfloat16)
    fc2_w[:, :action_dim] = exp_sd["model.final_layer.ffn.fc2.weight"].t().to(torch.bfloat16)
    fc2_b = torch.zeros(TILE, dtype=torch.float32)
    fc2_b[:action_dim] = exp_sd["model.final_layer.ffn.fc2.bias"].float()

    # Action normalizer
    torch.serialization.add_safe_globals([torch.nn.modules.container.ParameterDict])
    norm_pd = torch.load(paths["normalizer_path"], map_location="cpu", weights_only=True)
    action_scale = norm_pd["action"]["scale"].detach().float().clone()
    action_offset = norm_pd["action"]["offset"].detach().float().clone()
    if action_scale.numel() != action_dim or action_offset.numel() != action_dim:
        raise ValueError(
            f"Normalizer action dim ({action_scale.numel()}) != expert action_dim ({action_dim})"
        )

    return RDT2FoldedWeights(
        weight_paths=paths,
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
        act_w0=act_w0.contiguous(),
        act_b0=act_b0,
        act_w1=act_w1,
        act_b1=act_b1,
        act_w2=act_w2,
        act_b2=act_b2,
        c_pos_reg=c_pos_reg.contiguous(),
        expert_blocks=expert_blocks,
        fc1_w=fc1_w,
        fc1_b=fc1_b,
        fc2_w=fc2_w.contiguous(),
        fc2_b=fc2_b.contiguous(),
        state_w0=exp_sd["state_adaptor.0.weight"].float().clone(),
        state_b0=exp_sd["state_adaptor.0.bias"].float().clone(),
        state_w1=exp_sd["state_adaptor.2.weight"].float().clone(),
        state_b1=exp_sd["state_adaptor.2.bias"].float().clone(),
        state_w2=exp_sd["state_adaptor.4.weight"].float().clone(),
        state_b2_plus_pos=(exp_sd["state_adaptor.4.bias"].float() + exp_sd["model.state_pos_emb"].float().reshape(-1)).clone(),
        t_w0=exp_sd["model.t_embedder.mlp.0.weight"].float().clone(),
        t_b0=exp_sd["model.t_embedder.mlp.0.bias"].float().clone(),
        t_w1=exp_sd["model.t_embedder.mlp.2.weight"].float().clone(),
        t_b1=exp_sd["model.t_embedder.mlp.2.bias"].float().clone(),
        ada_w_time=torch.stack(ada_wt_list, dim=0).contiguous(),
        ada_w_state=torch.stack(ada_ws_list, dim=0).reshape(-1, C.E_HIDDEN).float().contiguous(),
        ada_b=torch.stack(ada_b_list, dim=0).contiguous(),
        ada_norm_w=torch.stack(ada_nw_list, dim=0).contiguous(),
        ada_is_gamma=torch.tensor(ada_ig_list, dtype=torch.bool),
        action_scale=action_scale,
        action_offset=action_offset,
        action_dim=action_dim,
        state_dim=state_dim,
    )
