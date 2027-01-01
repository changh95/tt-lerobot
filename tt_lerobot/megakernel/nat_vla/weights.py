"""NAT-VLA (``ahad-j/nat-vla-450m``) checkpoint loader, norm folding, and 8-bank Blackhole arena packing.

Linux 7.0 + TT-KMD 2.9.0 safety: EVERY tensor read from ``model.safetensors`` is immediately cloned
out of the ``MAP_PRIVATE`` file mmap into anonymous RAM so ``ttnn.from_torch`` never pins a >32 MiB
file-backed mmap.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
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


def pack_pair_striped_arena(
    ops_spec: Sequence[Tuple[torch.Tensor, int, int, Callable[[int, int], int]]],
    *,
    dtype: torch.dtype = torch.bfloat16,
    ncol: int = 11,
) -> torch.Tensor:
    """Column-staggered 8-bank ``[8, T_per_bank, 32, 32]`` arena packer (zero bank lockstep!).

    Each spec is ``(w_kn [K, N], np_pairs, piece, col_fn)``.
    Column ``x in 0..ncol-1`` owns ``n_x`` pairs and streams ``n_x * nq`` local pages ``j = 0..``.
    Page ``j`` of column ``x`` is stored in DRAM bank ``(x + j) % 8``.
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


# ------------------------------------------------------------------ structured weight dataclasses
@dataclass
class SigLIP2LayerWeights:
    """Folded SigLIP2-768 encoder layer weights (``W`` stored as ``[K, N]`` fp32)."""

    w_qkv: torch.Tensor  # [768, 2304] (LN1 gamma folded; Q scaled by 1/8)
    b_qkv: torch.Tensor  # [2304] (LN1 beta @ W_qkv + b; Q scaled by 1/8)
    w_o: torch.Tensor    # [768, 768]
    b_o: torch.Tensor    # [768]
    w_fc1: torch.Tensor  # [768, 3072] (LN2 gamma folded)
    b_fc1: torch.Tensor  # [3072] (LN2 beta @ W_fc1 + b)
    w_fc2: torch.Tensor  # [3072, 768]
    b_fc2: torch.Tensor  # [768]


@dataclass
class LFM2ConvLayerWeights:
    """Unfolded LFM2 ShortConv layer weights (``W`` stored as ``[K, N]`` fp32)."""

    layer_idx: int
    op_norm_w: torch.Tensor    # [1024]
    w_in_proj: torch.Tensor    # [1024, 3072] ([B(1024) | C(1024) | x(1024)])
    conv_w: torch.Tensor       # [3, 1024] (tap 0 = t-2, tap 1 = t-1, tap 2 = t)
    w_out_proj: torch.Tensor   # [1024, 1024]
    ffn_norm_w: torch.Tensor   # [1024]
    w_gu: torch.Tensor         # [1024, 9216] ([up=w3(4608) | gate=w1(4608)])
    w_down: torch.Tensor       # [4608, 1024]


@dataclass
class LFM2AttnLayerWeights:
    """Unfolded LFM2 FullAttention layer weights (``W`` stored as ``[K, N]`` fp32)."""

    layer_idx: int
    op_norm_w: torch.Tensor       # [1024]
    w_qkv: torch.Tensor           # [1024, 2048] ([Q(1024) | K(512) | V(512)])
    q_norm_scaled: torch.Tensor   # [64] (q_layernorm.weight * (1/8))
    k_norm_w: torch.Tensor        # [64] (k_layernorm.weight)
    w_out_proj: torch.Tensor      # [1024, 1024]
    ffn_norm_w: torch.Tensor      # [1024]
    w_gu: torch.Tensor            # [1024, 9216] ([up=w3(4608) | gate=w1(4608)])
    w_down: torch.Tensor          # [4608, 1024]


@dataclass
class NATVLAWeights:
    """All weights of ``ahad-j/nat-vla-450m`` loaded into anonymous host RAM."""

    repo_id: str
    snapshot_dir: str
    vlm_dir: str
    tokenizer_dir: str
    config_json: Dict[str, Any]
    # Stage 1: SigLIP2-768 + 2-layer MLP Projector
    w_patch: torch.Tensor            # [768, 768]
    pos_plus_b_patch: torch.Tensor   # [256, 768]
    siglip_layers: List[SigLIP2LayerWeights]
    post_ln_w: torch.Tensor          # [768]
    post_ln_b: torch.Tensor          # [768]
    w_proj1: torch.Tensor            # [3072, 2560] (projector.layer_norm.weight folded!)
    b_proj1: torch.Tensor            # [2560] (projector.layer_norm.bias @ w_proj1 + b!)
    w_proj2: torch.Tensor            # [2560, 1024]
    b_proj2: torch.Tensor            # [1024]
    # Stage 2 & Stage 3: 16L LFM2-350M + tied embeddings / NAT lm_head
    embed_tokens: torch.Tensor       # [91401, 1024] bf16 (tied to lm_head!)
    action_embed: torch.Tensor       # [25600, 1024] bf16 (slice [65801:91401])
    w_lm_head: torch.Tensor          # [1024, 25600] fp32 (transpose of action_embed)
    lfm2_layers: List[LFM2ConvLayerWeights | LFM2AttnLayerWeights]
    embedding_norm_w: torch.Tensor   # [1024]
    # Optional dataset stats
    state_q01: Optional[torch.Tensor] = None
    state_q99: Optional[torch.Tensor] = None
    action_min: Optional[torch.Tensor] = None
    action_max: Optional[torch.Tensor] = None


def resolve_vlm_snapshot(
    repo_or_dir: str = C.DEFAULT_VLM_REPO,
    revision: Optional[str] = None,
) -> Path:
    p = Path(repo_or_dir)
    if p.is_dir() and (p / "model.safetensors").exists():
        return p
    if revision is None and repo_or_dir == C.DEFAULT_VLM_REPO:
        revision = C.DEFAULT_VLM_REVISION
    from huggingface_hub import snapshot_download

    patterns = ["config.json", "model.safetensors", "vlm/*", "policy_*", "norm_stats.json"]
    try:
        return Path(
            snapshot_download(
                repo_or_dir,
                revision=revision,
                allow_patterns=patterns,
                local_files_only=True,
            )
        )
    except Exception:
        return Path(
            snapshot_download(
                repo_or_dir,
                revision=revision,
                allow_patterns=patterns,
            )
        )


def resolve_tokenizer_snapshot(
    repo_or_dir: str = C.DEFAULT_TOKENIZER_REPO,
    revision: Optional[str] = None,
) -> Path:
    p = Path(repo_or_dir)
    if p.is_dir() and (p / "model.safetensors").exists():
        return p
    if revision is None and repo_or_dir == C.DEFAULT_TOKENIZER_REPO:
        revision = C.DEFAULT_TOKENIZER_REVISION
    from huggingface_hub import snapshot_download

    try:
        return Path(
            snapshot_download(
                repo_or_dir,
                revision=revision,
                allow_patterns=["config.json", "model.safetensors"],
                local_files_only=True,
            )
        )
    except Exception:
        return Path(
            snapshot_download(
                repo_or_dir,
                revision=revision,
                allow_patterns=["config.json", "model.safetensors"],
            )
        )


def _load_optional_norm_stats(
    snap: Path,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    state_q01 = state_q99 = action_min = action_max = None
    ns_path = snap / "norm_stats.json"
    if ns_path.exists():
        ns = json.loads(ns_path.read_text())
        if ns.get("state_q01") is not None and ns.get("state_q99") is not None:
            state_q01 = torch.tensor(ns["state_q01"], dtype=torch.float32)
            state_q99 = torch.tensor(ns["state_q99"], dtype=torch.float32)
        if ns.get("action_min") is not None and ns.get("action_max") is not None:
            action_min = torch.tensor(ns["action_min"], dtype=torch.float32)
            action_max = torch.tensor(ns["action_max"], dtype=torch.float32)
        return state_q01, state_q99, action_min, action_max

    for cand in sorted(snap.glob("policy_preprocessor_*normalizer*.safetensors")):
        with safe_open(str(cand), framework="pt") as sf:
            keys = set(sf.keys())
            if "observation.state.q01" in keys and "observation.state.q99" in keys:
                state_q01 = sf.get_tensor("observation.state.q01").float().clone()
                state_q99 = sf.get_tensor("observation.state.q99").float().clone()
            if "action.min" in keys and "action.max" in keys:
                action_min = sf.get_tensor("action.min").float().clone()
                action_max = sf.get_tensor("action.max").float().clone()
        break
    return state_q01, state_q99, action_min, action_max


def load_nat_vla_weights(
    repo_or_dir: str = C.DEFAULT_VLM_REPO,
    *,
    vlm_revision: Optional[str] = None,
    tokenizer_repo_or_dir: str = C.DEFAULT_TOKENIZER_REPO,
    tokenizer_revision: Optional[str] = None,
) -> NATVLAWeights:
    """Load and clone all NAT-VLA weights out of safetensors mmap into anonymous RAM."""
    snap = resolve_vlm_snapshot(repo_or_dir, revision=vlm_revision)
    tok_snap = resolve_tokenizer_snapshot(tokenizer_repo_or_dir, revision=tokenizer_revision)
    cfg = json.loads((snap / "config.json").read_text())

    with safe_open(os.path.join(str(snap), "model.safetensors"), framework="pt") as f:
        def get_f32(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.float32).clone()

        def get_bf16(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.bfloat16).clone()

        # ---------------- Stage 1: SigLIP2-768 (12L) + 2-layer MLP Projector
        vp = "vlm.model.vision_tower"
        w_patch = get_f32(f"{vp}.embeddings.patch_embedding.weight").t().contiguous()  # [768, 768]
        b_patch = get_f32(f"{vp}.embeddings.patch_embedding.bias")                     # [768]
        pos_emb = get_f32(f"{vp}.embeddings.position_embedding.weight")                # [256, 768]
        pos_plus_b_patch = (pos_emb + b_patch[None, :]).contiguous()

        siglip_layers: List[SigLIP2LayerWeights] = []
        for l in range(C.S_L):
            lp = f"{vp}.encoder.layers.{l}"
            g1 = get_f32(f"{lp}.layer_norm1.weight")
            b1 = get_f32(f"{lp}.layer_norm1.bias")
            wq = get_f32(f"{lp}.self_attn.q_proj.weight").t() * C.S_Q_SCALE
            bq = get_f32(f"{lp}.self_attn.q_proj.bias") * C.S_Q_SCALE
            wk = get_f32(f"{lp}.self_attn.k_proj.weight").t()
            bk = get_f32(f"{lp}.self_attn.k_proj.bias")
            wv = get_f32(f"{lp}.self_attn.v_proj.weight").t()
            bv = get_f32(f"{lp}.self_attn.v_proj.bias")
            w_qkv_raw = torch.cat([wq, wk, wv], dim=1)
            b_qkv_raw = torch.cat([bq, bk, bv], dim=0)
            w_qkv = (w_qkv_raw * g1[:, None]).contiguous()
            b_qkv = (b_qkv_raw + b1 @ w_qkv_raw).contiguous()

            w_o = get_f32(f"{lp}.self_attn.out_proj.weight").t().contiguous()
            b_o = get_f32(f"{lp}.self_attn.out_proj.bias")

            g2 = get_f32(f"{lp}.layer_norm2.weight")
            b2 = get_f32(f"{lp}.layer_norm2.bias")
            w_fc1_raw = get_f32(f"{lp}.mlp.fc1.weight").t()
            b_fc1_raw = get_f32(f"{lp}.mlp.fc1.bias")
            w_fc1 = (w_fc1_raw * g2[:, None]).contiguous()
            b_fc1 = (b_fc1_raw + b2 @ w_fc1_raw).contiguous()

            w_fc2 = get_f32(f"{lp}.mlp.fc2.weight").t().contiguous()
            b_fc2 = get_f32(f"{lp}.mlp.fc2.bias")
            siglip_layers.append(SigLIP2LayerWeights(w_qkv, b_qkv, w_o, b_o, w_fc1, b_fc1, w_fc2, b_fc2))

        post_ln_w = get_f32(f"{vp}.post_layernorm.weight")
        post_ln_b = get_f32(f"{vp}.post_layernorm.bias")

        mp = "vlm.model.multi_modal_projector"
        gp = get_f32(f"{mp}.layer_norm.weight")
        bp = get_f32(f"{mp}.layer_norm.bias")
        w_p1_raw = get_f32(f"{mp}.linear_1.weight").t()  # [3072, 2560]
        b_p1_raw = get_f32(f"{mp}.linear_1.bias")        # [2560]
        w_proj1 = (w_p1_raw * gp[:, None]).contiguous()
        b_proj1 = (b_p1_raw + bp @ w_p1_raw).contiguous()
        w_proj2 = get_f32(f"{mp}.linear_2.weight").t().contiguous()  # [2560, 1024]
        b_proj2 = get_f32(f"{mp}.linear_2.bias")                     # [1024]

        # ---------------- Stage 2 & Stage 3: 16L LFM2-350M (UNFOLDED RMSNorm for exact parity!)
        lm_head_full_f32 = get_f32("vlm.lm_head.weight")  # [91401, 1024]
        assert lm_head_full_f32.shape == (C.TOTAL_VOCAB_SIZE, C.P_HIDDEN), lm_head_full_f32.shape
        embed_tokens = lm_head_full_f32.to(torch.bfloat16).contiguous()
        action_embed = embed_tokens[C.FIRST_ACTION_TOKEN :].contiguous()  # [25600, 1024] bf16
        w_lm_head = lm_head_full_f32[C.FIRST_ACTION_TOKEN :].t().contiguous()  # [1024, 25600] fp32

        tp = "vlm.model.language_model"
        embedding_norm_w = get_f32(f"{tp}.embedding_norm.weight")

        lfm2_layers: List[LFM2ConvLayerWeights | LFM2AttnLayerWeights] = []
        for l in range(C.P_L):
            lp = f"{tp}.layers.{l}"
            op_nw = get_f32(f"{lp}.operator_norm.weight")
            ffn_nw = get_f32(f"{lp}.ffn_norm.weight")
            # Lfm2MLP: w2(silu(w1(x)) * w3(x)) -> pair layout [up=w3(4608) | gate=w1(4608)]
            w_up = get_f32(f"{lp}.feed_forward.w3.weight").t()
            w_gate = get_f32(f"{lp}.feed_forward.w1.weight").t()
            w_gu = torch.cat([w_up, w_gate], dim=1).contiguous()  # [1024, 9216]
            w_down = get_f32(f"{lp}.feed_forward.w2.weight").t().contiguous()  # [4608, 1024]

            if C.P_LAYER_TYPES[l] == "conv":
                w_in = get_f32(f"{lp}.conv.in_proj.weight").t().contiguous()    # [1024, 3072]
                # conv.weight: [1024, 1, 3] -> [3, 1024] where tap 0=t-2, tap 1=t-1, tap 2=t
                cw = get_f32(f"{lp}.conv.conv.weight").squeeze(1).t().contiguous()
                w_out = get_f32(f"{lp}.conv.out_proj.weight").t().contiguous()  # [1024, 1024]
                lfm2_layers.append(
                    LFM2ConvLayerWeights(l, op_nw, w_in, cw, w_out, ffn_nw, w_gu, w_down)
                )
            else:
                wq = get_f32(f"{lp}.self_attn.q_proj.weight").t()
                wk = get_f32(f"{lp}.self_attn.k_proj.weight").t()
                wv = get_f32(f"{lp}.self_attn.v_proj.weight").t()
                w_qkv = torch.cat([wq, wk, wv], dim=1).contiguous()  # [1024, 2048]
                qn_sc = (get_f32(f"{lp}.self_attn.q_layernorm.weight") * C.P_Q_SCALE).contiguous()
                kn_w = get_f32(f"{lp}.self_attn.k_layernorm.weight").contiguous()
                w_out = get_f32(f"{lp}.self_attn.out_proj.weight").t().contiguous()
                lfm2_layers.append(
                    LFM2AttnLayerWeights(l, op_nw, w_qkv, qn_sc, kn_w, w_out, ffn_nw, w_gu, w_down)
                )

    state_q01, state_q99, action_min, action_max = _load_optional_norm_stats(snap)

    return NATVLAWeights(
        repo_id=repo_or_dir,
        snapshot_dir=str(snap),
        vlm_dir=str(snap / "vlm"),
        tokenizer_dir=str(tok_snap),
        config_json=cfg,
        w_patch=w_patch,
        pos_plus_b_patch=pos_plus_b_patch,
        siglip_layers=siglip_layers,
        post_ln_w=post_ln_w,
        post_ln_b=post_ln_b,
        w_proj1=w_proj1,
        b_proj1=b_proj1,
        w_proj2=w_proj2,
        b_proj2=b_proj2,
        embed_tokens=embed_tokens,
        action_embed=action_embed,
        w_lm_head=w_lm_head,
        lfm2_layers=lfm2_layers,
        embedding_norm_w=embedding_norm_w,
        state_q01=state_q01,
        state_q99=state_q99,
        action_min=action_min,
        action_max=action_max,
    )
