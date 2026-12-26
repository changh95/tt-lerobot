"""LingBot-VLA 2.0 checkpoint weight loader, algebraic norm folding, MoE/AdaRMS packers, & 8-bank striping.

Linux 7.0 + TT-KMD 2.9.0 safety: every tensor loaded from ``model.safetensors`` is cloned out of
the file mmap into anonymous RAM so ``ttnn.from_torch`` never pins a >32 MiB ``MAP_PRIVATE`` mmap.
"""

from __future__ import annotations

from contextlib import ExitStack
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def pad_k_n(w_kn: torch.Tensor, k_pad: int, n_pad: int) -> torch.Tensor:
    out = torch.zeros(k_pad, n_pad, dtype=w_kn.dtype)
    out[: w_kn.shape[0], : w_kn.shape[1]] = w_kn
    return out


def pad_vec(v: torch.Tensor, n_pad: int) -> torch.Tensor:
    out = torch.zeros(n_pad, dtype=v.dtype)
    out[: v.numel()] = v
    return out


def _round_bfp8(w: torch.Tensor) -> torch.Tensor:
    """Emulate exact bfloat8_b per-16-element tile-face row shared-exponent quantization for exact LN colsum."""
    k, n = w.shape
    t = w.float().reshape(k // 16, 16, n // 16, 16).permute(0, 2, 1, 3)
    amax = t.abs().amax(dim=-1, keepdim=True)
    nz = amax > 0
    exp = torch.where(
        nz,
        torch.floor(torch.log2(torch.where(nz, amax, torch.ones_like(amax)))),
        torch.zeros_like(amax),
    )
    step = torch.ldexp(torch.ones_like(exp), (exp - 6).to(torch.int32))
    q = torch.where(nz, torch.round(t / step).clamp(-127.0, 127.0) * step, torch.zeros_like(t))
    return q.permute(0, 2, 1, 3).reshape(k, n)


def _ext_row(row0: torch.Tensor, row1: Optional[torch.Tensor] = None) -> torch.Tensor:
    e = torch.zeros(TILE, row0.numel(), dtype=torch.float32)
    e[0] = row0.float()
    if row1 is not None:
        e[1] = row1.float()
    return e


def _ln_fold(
    wt: torch.Tensor,
    b: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    col_scale: Optional[torch.Tensor] = None,
    wdtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    wt, b, g, beta = wt.float(), b.float(), g.float(), beta.float()
    wf = g[:, None] * wt
    bias = beta @ wt + b
    if col_scale is not None:
        wf = wf * col_scale[None]
        bias = bias * col_scale
    wq = _round_bfp8(wf)
    return wf.to(wdtype), _ext_row(wq.sum(0), bias)


def _vision_rope_table(cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = cos.shape[-1] // 2
    sgn = torch.ones(cos.shape[-1], dtype=torch.float32)
    sgn[:half] = -1.0
    return torch.cat([cos.float(), sin.float() * sgn], -1)


# ------------------------------------------------------------------ structured weight dataclasses
@dataclass
class PrefixLayerWeights:
    """Folded Qwen3-4B layer weights (``W`` stored as ``[K, N]`` bf16)."""

    w_qkv: torch.Tensor  # [2560, 6144] ([Q(4096)|K(1024)|V(1024)], input_layernorm folded!)
    q_norm_w_scaled: torch.Tensor  # [128] (q_norm.weight * 1/sqrt(128))
    k_norm_w: torch.Tensor  # [128]
    w_o: Optional[torch.Tensor]  # [4096, 2560] (None on layer 35)
    w_gu: Optional[torch.Tensor]  # [2560, 19456] ([up(9728)|gate(9728)], post_attn_ln folded; None on layer 35)
    w_down: Optional[torch.Tensor]  # [9728, 2560] (None on layer 35)


@dataclass
class ExpertLayerWeights:
    """36L Qwen2 Sparse-MoE AdaRMS Action Expert layer weights (``W`` stored as ``[K, N]``)."""

    w_qkv: torch.Tensor  # [768, 6144] bf16 ([Q(4096)*scale | K(1024) | V(1024)])
    b_qkv: torch.Tensor  # [6144] fp32 ([b_q*scale | b_k | b_v])
    w_o: torch.Tensor  # [4096, 768] bf16
    w_router: torch.Tensor  # [768, 32] bf16 (fp32 dot product via HiFi4!)
    e_bias: torch.Tensor  # [32] fp32 (e_score_correction_bias)
    w_sh_gu: torch.Tensor  # [768, 1536] bf16 ([up(768)|gate(768)], padded 704->768)
    w_sh_down: torch.Tensor  # [768, 768] bf16 (padded 704->768)
    w_moe_gu: torch.Tensor  # [32, 768, 1024] bf16 ([up(512)|gate(512)])
    w_moe_down: torch.Tensor  # [32, 512, 768] bf16
    # Host-kept AdaRMS parameters for exact zero-overhead per-num_steps precomputation:
    in_norm_w: torch.Tensor  # [768] fp32
    in_gamma_w: torch.Tensor  # [768, 768] fp32
    in_gamma_b: torch.Tensor  # [768] fp32
    in_beta_w: torch.Tensor  # [768, 768] fp32
    in_beta_b: torch.Tensor  # [768] fp32
    post_norm_w: torch.Tensor  # [768] fp32
    post_gamma_w: torch.Tensor  # [768, 768] fp32
    post_gamma_b: torch.Tensor  # [768] fp32
    post_beta_w: torch.Tensor  # [768, 768] fp32
    post_beta_b: torch.Tensor  # [768] fp32


@dataclass
class LingBotVLAv2FoldedWeights:
    """All LingBot-VLA 2.0 weights cloned out of mmap into anonymous RAM and algebraically folded."""

    repo_id: str
    snapshot_dir: str
    tokenizer_json_path: str
    config_json: Dict[str, Any]
    chunk_size: int
    n_action_steps: int
    num_cameras: int
    default_num_steps: int
    raw_action_dim: int
    raw_state_dim: int

    # Stage 1: Vision (24L Qwen3-VL-4B ViT + 3 DeepStack + Final Merger, out=2560)
    vision: Dict[str, Any]

    # Stage 2: Prefix (36L Qwen3-VL-4B LLM + static align query tokens)
    embed_tokens: torch.Tensor  # [151936, 2560] bf16
    align_query_embs: torch.Tensor  # [16, 2560] bf16 (empty [0, 2560] if align_params disabled)
    prefix_layers: List[PrefixLayerWeights]

    # Stage 3: Action Expert (36L Qwen2 Sparse-MoE AdaRMS)
    w_state_proj: torch.Tensor  # [64, 768] fp32
    b_state_proj: torch.Tensor  # [768] fp32
    w_act_in: torch.Tensor  # [64, 768] fp32
    b_act_in: torch.Tensor  # [768] fp32
    w_mlp_in_act: torch.Tensor  # [768, 768] fp32 (first 768 cols of action_time_mlp_in)
    w_mlp_in_time: torch.Tensor  # [768, 768] fp32 (second 768 cols of action_time_mlp_in)
    b_mlp_in: torch.Tensor  # [768] fp32
    w_mlp_out: torch.Tensor  # [768, 768] fp32
    b_mlp_out: torch.Tensor  # [768] fp32
    w_act_out: torch.Tensor  # [768, 64] fp32 (final RMSNorm weight folded in!)
    b_act_out: torch.Tensor  # [64] fp32
    expert_layers: List[ExpertLayerWeights]

    # Preprocessor / postprocessor stats
    state_stats: Dict[str, torch.Tensor]
    action_stats: Dict[str, torch.Tensor]

    def precompute_step_schedule(self, num_steps: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Precompute exact AdaRMS vectors & ``b_mlp_in_time`` for runtime ``num_steps in 1..16``.

        Returns:
          - ``ada_tab``: ``[num_steps, 36 * 4, 768]`` fp32
              For layer ``l``: ``[scale1, shift1, scale2, shift2]`` where
              ``scale = norm.weight * (1.0 + gamma(time_emb))`` and ``shift = beta(time_emb)``.
          - ``b_mlp_in_time``: ``[num_steps, 768]`` fp32
              ``time_emb @ w_mlp_in_time + b_mlp_in``.
        """
        n = int(num_steps)
        dt = -1.0 / float(n)
        t_vals = []
        t_cur = 1.0
        for _ in range(n):
            t_vals.append(t_cur)
            t_cur = t_cur + dt

        time_embs = torch.stack([C.create_sinusoidal_pos_embedding(tv, C.E_HIDDEN) for tv in t_vals], dim=0)  # [N, 768]
        b_mlp_in_time = time_embs @ self.w_mlp_in_time + self.b_mlp_in[None, :]  # [N, 768]

        ada_tab = torch.empty((n, C.E_L * 4, C.E_HIDDEN), dtype=torch.float32)
        for l, lay in enumerate(self.expert_layers):
            g1 = F.linear(time_embs, lay.in_gamma_w, lay.in_gamma_b)
            b1 = F.linear(time_embs, lay.in_beta_w, lay.in_beta_b)
            g2 = F.linear(time_embs, lay.post_gamma_w, lay.post_gamma_b)
            b2 = F.linear(time_embs, lay.post_beta_w, lay.post_beta_b)
            ada_tab[:, 4 * l + 0, :] = lay.in_norm_w[None, :] * (1.0 + g1)
            ada_tab[:, 4 * l + 1, :] = b1
            ada_tab[:, 4 * l + 2, :] = lay.post_norm_w[None, :] * (1.0 + g2)
            ada_tab[:, 4 * l + 3, :] = b2
        return ada_tab, b_mlp_in_time


def resolve_snapshot(repo_or_dir: str) -> str:
    p = Path(repo_or_dir)
    if p.is_dir() and ((p / "model.safetensors").exists() or (p / "model.safetensors.index.json").exists()):
        return str(p)
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(repo_or_dir, local_files_only=True)
    except Exception:
        return snapshot_download(repo_or_dir)


class _SafeTensorReader:
    """Unified context-managed reader over either single ``model.safetensors`` or sharded ``model.safetensors.index.json``."""

    def __init__(self, snap: Path) -> None:
        self._snap = snap
        self._stack = ExitStack()
        self._single = None
        self._weight_map: Dict[str, str] = {}
        self._shards: Dict[str, Any] = {}

    def __enter__(self) -> "_SafeTensorReader":
        single_p = self._snap / "model.safetensors"
        index_p = self._snap / "model.safetensors.index.json"
        if single_p.exists():
            self._single = self._stack.enter_context(safe_open(str(single_p), framework="pt"))
        elif index_p.exists():
            idx = json.loads(index_p.read_text())
            self._weight_map = dict(idx["weight_map"])
            for shard_name in sorted(set(self._weight_map.values())):
                self._shards[shard_name] = self._stack.enter_context(
                    safe_open(str(self._snap / shard_name), framework="pt")
                )
        else:
            raise FileNotFoundError(f"Neither model.safetensors nor model.safetensors.index.json found in {self._snap}")
        return self

    def __exit__(self, *exc) -> None:
        self._stack.close()

    def keys(self) -> List[str]:
        if self._single is not None:
            return list(self._single.keys())
        return list(self._weight_map.keys())

    def get_tensor(self, key: str) -> torch.Tensor:
        if self._single is not None:
            return self._single.get_tensor(key)
        return self._shards[self._weight_map[key]].get_tensor(key)


def _load_norm_stats(snap: Path) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    state_stats: Dict[str, torch.Tensor] = {}
    action_stats: Dict[str, torch.Tensor] = {}
    for fn in (
        "policy_preprocessor_step_3_normalizer_processor.safetensors",
        "policy_postprocessor_step_1_unnormalizer_processor.safetensors",
    ):
        p = snap / fn
        if not p.exists():
            continue
        with safe_open(str(p), framework="pt") as sf:
            for k in sf.keys():
                if k.startswith("observation.state."):
                    state_stats[k[len("observation.state.") :]] = sf.get_tensor(k).float().clone()
                elif k.startswith("action."):
                    action_stats[k[len("action.") :]] = sf.get_tensor(k).float().clone()
    return state_stats, action_stats


def _maybe_augment_upstream_yaml_config(
    snap: Path,
    cfg: Dict[str, Any],
    state_stats: Dict[str, torch.Tensor],
    action_stats: Dict[str, torch.Tensor],
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor], Dict[str, torch.Tensor], int, int, int]:
    """Support upstream sharded checkpoints (e.g. ``openroboto-ai/lingbot-vla-v2-6b-libero``) with YAML + JSON stats.

    Preserves 100% of existing LeRobot checkpoints (e.g. ``lerobot/lingbot_vla_v2_robotwin``) unchanged.
    """
    in_feats = cfg.get("input_features") or {}
    out_feats = cfg.get("output_features") or {}
    if in_feats and ("state_slots" in cfg or "canonical_joints" in cfg):
        num_cams = sum(1 for v in in_feats.values() if v.get("type") == "VISUAL") or C.DEFAULT_NUM_CAMERAS
        st_dim = int(in_feats.get("observation.state", {}).get("shape", [C.DEFAULT_RAW_DIM])[0])
        act_dim = int(out_feats.get("action", {}).get("shape", [C.DEFAULT_RAW_DIM])[0])
        return cfg, state_stats, action_stats, num_cams, st_dim, act_dim

    train_dir = snap / "training"
    robot_yaml = train_dir / "libero.yaml"
    full_yaml = train_dir / "libero_full.yaml"
    norm_json = train_dir / "norm_stats.json"
    if not robot_yaml.exists():
        return cfg, state_stats, action_stats, C.DEFAULT_NUM_CAMERAS, C.DEFAULT_RAW_DIM, C.DEFAULT_RAW_DIM

    import yaml

    cfg = dict(cfg)
    ry = yaml.safe_load(robot_yaml.read_text()) or {}
    fy = yaml.safe_load(full_yaml.read_text()) if full_yaml.exists() else {}

    # Ordered canonical joints from training YAML (e.g. [{"end.position": 14}, {"effector.position": 2}])
    joints_list = (fy.get("data") or {}).get("joints") or []
    if joints_list:
        canon_joints: Dict[str, int] = {}
        for item in joints_list:
            if isinstance(item, dict):
                for jname, jdim in item.items():
                    canon_joints[str(jname)] = int(jdim)
        if canon_joints:
            cfg["canonical_joints"] = canon_joints

    def _parse_yaml_slots(entries: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], int]:
        slots: Dict[str, Any] = {}
        max_end = 0
        for item in entries or []:
            for name, spec in item.items():
                origin_keys = spec.get("origin_keys") or []
                slots[str(name)] = {"origin_keys": origin_keys}
                for origin in origin_keys:
                    for sp in origin.values():
                        max_end = max(max_end, int(sp["end"]))
        return slots, max_end

    state_slots, st_dim = _parse_yaml_slots(ry.get("states") or [])
    action_slots, act_dim = _parse_yaml_slots(ry.get("actions") or [])
    if state_slots:
        cfg["state_slots"] = state_slots
    if action_slots:
        cfg["action_slots"] = action_slots

    cams = ry.get("images") or (fy.get("data") or {}).get("cameras") or []
    num_cams = len(cams) or 2

    # Map upstream norm_type (e.g. bounds_99_woclip -> QUANTILES) and assemble flat raw stats from norm_stats.json
    cfg.setdefault("normalization_mapping", {"VISUAL": "IDENTITY", "STATE": "QUANTILES", "ACTION": "QUANTILES"})
    if norm_json.exists() and not state_stats and not action_stats:
        ns = (json.loads(norm_json.read_text())).get("norm_stats") or {}

        def _assemble_flat(slots: Dict[str, Any], total_dim: int) -> Dict[str, torch.Tensor]:
            flat: Dict[str, torch.Tensor] = {}
            for stat_k in ("q01", "q99", "mean", "std", "min", "max"):
                buf = torch.zeros(total_dim, dtype=torch.float32)
                found_any = False
                for slot_name, spec in slots.items():
                    jstats = ns.get(slot_name) or {}
                    if stat_k not in jstats:
                        continue
                    vals = torch.tensor(jstats[stat_k], dtype=torch.float32).reshape(-1)
                    off = 0
                    for origin in spec.get("origin_keys") or []:
                        for sp in origin.values():
                            s0, s1 = int(sp["start"]), int(sp["end"])
                            w = s1 - s0
                            buf[s0:s1] = vals[off : off + w]
                            off += w
                            found_any = True
                if found_any:
                    flat[stat_k] = buf
            return flat

        if state_slots and st_dim > 0:
            state_stats = _assemble_flat(state_slots, st_dim)
        if action_slots and act_dim > 0:
            action_stats = _assemble_flat(action_slots, act_dim)

    return cfg, state_stats, action_stats, int(num_cams), int(st_dim or C.DEFAULT_RAW_DIM), int(act_dim or C.DEFAULT_RAW_DIM)


def _compute_align_query_tokens(
    get_f32,
    align_params: Dict[str, Any],
) -> torch.Tensor:
    """Exact match to ``FlowMatchingV2._align_query_tokens()`` (pure static weight-only constant!)."""
    if not align_params:
        return torch.zeros(0, C.V_HIDDEN, dtype=torch.bfloat16)

    n = int(align_params["num_task_tokens"])
    depth = align_params["depth"]
    use_future_depth = bool(depth.get("use_future_depth", False))
    use_future_video = bool(align_params.get("use_future_video", False))
    video = {**depth, **(align_params.get("video") or {})} if use_future_video else {}
    use_future_video_patch = bool(video.get("use_patch_loss", True)) if use_future_video else False
    use_current_video_patch = bool(video.get("use_current_patch_loss", False)) if use_future_video else False
    use_current_shared_task_proj = (
        bool(video.get("use_current_shared_task_proj", use_current_video_patch)) if use_future_video else False
    )
    use_future_video_cls = bool(video.get("use_cls_loss", False)) if use_future_video else False
    share_future = bool(video.get("share_future_depth_query", False)) if use_future_video else False
    use_shared_future_proj = bool(video.get("use_shared_future_task_proj", False)) if use_future_video else False

    def pool(embs: torch.Tensor) -> torch.Tensor:
        return embs.view(n, -1, embs.shape[-1]).mean(dim=1)

    current = pool(get_f32("model.depth_align_embs"))
    if use_current_shared_task_proj:
        cv = pool(get_f32("model.current_video_align_embs"))
        w = get_f32("model.current_shared_task_proj.weight")
        b = get_f32("model.current_shared_task_proj.bias")
        current = F.linear(torch.cat([current, cv], dim=-1), w, b)
    tokens = [current]
    if use_future_video_cls:
        tokens.append(get_f32("model.future_video_cls_align_emb.weight"))
    if use_future_video_patch and not share_future:
        tokens.append(pool(get_f32("model.future_video_align_embs")))
    if use_future_depth:
        future = pool(get_f32("model.future_depth_align_embs"))
        if use_shared_future_proj:
            fv = pool(get_f32("model.future_video_align_embs"))
            w = get_f32("model.future_shared_task_proj.weight")
            b = get_f32("model.future_shared_task_proj.bias")
            future = F.linear(torch.cat([future, fv], dim=-1), w, b)
        tokens.append(future)
    return torch.cat(tokens, dim=0).to(torch.bfloat16).contiguous()


def load_lingbot_vla_v2_weights(
    repo_or_dir: str = "lerobot/lingbot_vla_v2_robotwin",
) -> LingBotVLAv2FoldedWeights:
    """Load, clone out of mmap into anonymous RAM, and algebraically fold all LingBot-VLA 2.0 weights."""
    snap = Path(resolve_snapshot(repo_or_dir))
    cfg = json.loads((snap / "config.json").read_text())

    tok_json = snap / "tokenizer.json"
    if not tok_json.exists():
        tok_json = snap / "tokenizer" / "tokenizer.json"
    if not tok_json.exists():
        tok_json = snap / "chat_template_tokenizer" / "tokenizer.json"
    if not tok_json.exists():
        from huggingface_hub import hf_hub_download

        tok_repo = str(cfg.get("tokenizer_path", "Qwen/Qwen3-VL-4B-Instruct"))
        if tok_repo.startswith("/"):
            tok_repo = "Qwen/Qwen3-VL-4B-Instruct"
        tok_json = Path(hf_hub_download(tok_repo, "tokenizer.json"))

    state_stats, action_stats = _load_norm_stats(snap)
    cfg, state_stats, action_stats, num_cams, raw_st_dim, raw_act_dim = _maybe_augment_upstream_yaml_config(
        snap, cfg, state_stats, action_stats
    )

    with _SafeTensorReader(snap) as f:
        available_keys = set(f.keys())

        def get_f32(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.float32).clone()

        def get_bf16(k: str) -> torch.Tensor:
            return f.get_tensor(k).to(torch.bfloat16).clone()

        # ---------------- Stage 1: Vision (24L Qwen3-VL-4B ViT + 3 DeepStack + Final Merger, out=2560)
        vp = "model.qwenvl_with_expert.qwenvl.model.visual."
        vision: Dict[str, Any] = {}
        pw = get_f32(vp + "patch_embed.proj.weight")
        vision["patch"] = C.fold_temporal_patch_weight(pw).t().contiguous().to(torch.bfloat16)
        grid2 = torch.tensor([[1, C.GRID_SIDE, C.GRID_SIDE], [1, C.GRID_SIDE, C.GRID_SIDE]], dtype=torch.long)
        pos2 = C.vision_pos_embeds(get_f32(vp + "pos_embed.weight"), grid2)
        vision["posb"] = (pos2 + get_f32(vp + "patch_embed.proj.bias")[None]).float()
        cos_v, sin_v = C.vision_rope_tables(torch.tensor([[1, C.GRID_SIDE, C.GRID_SIDE]], dtype=torch.long))
        vision["rope"] = _vision_rope_table(cos_v, sin_v)

        att_scale = float(C.VIS_HD_DIM) ** -0.5
        qscale = torch.ones(3 * C.VIS_HIDDEN, dtype=torch.float32)
        qscale[: C.VIS_HIDDEN] = att_scale
        blocks = []
        for i in range(C.VIS_DEPTH):
            p = f"{vp}blocks.{i}."
            wq, xq = _ln_fold(
                get_f32(p + "attn.qkv.weight").t(),
                get_f32(p + "attn.qkv.bias"),
                get_f32(p + "norm1.weight"),
                get_f32(p + "norm1.bias"),
                qscale,
            )
            w1, x1 = _ln_fold(
                get_f32(p + "mlp.linear_fc1.weight").t(),
                get_f32(p + "mlp.linear_fc1.bias"),
                get_f32(p + "norm2.weight"),
                get_f32(p + "norm2.bias"),
                None,
            )
            blocks.append(
                {
                    "qkv": wq,
                    "qkv_x": xq,
                    "proj": get_f32(p + "attn.proj.weight").t().to(torch.bfloat16),
                    "proj_x": _ext_row(get_f32(p + "attn.proj.bias")),
                    "fc1": w1,
                    "fc1_x": x1,
                    "fc2": get_f32(p + "mlp.linear_fc2.weight").t().to(torch.bfloat16),
                    "fc2_x": _ext_row(get_f32(p + "mlp.linear_fc2.bias")),
                }
            )
        vision["blocks"] = blocks

        mergers = []
        for name, post in [(f"{vp}deepstack_merger_list.{d}.", True) for d in range(3)] + [(f"{vp}merger.", False)]:
            g, beta = get_f32(name + "norm.weight"), get_f32(name + "norm.bias")
            if not post:
                g, beta = g.repeat(4), beta.repeat(4)
            w1t, b1 = get_f32(name + "linear_fc1.weight").t(), get_f32(name + "linear_fc1.bias")
            wf = (g[:, None] * w1t).to(torch.bfloat16)
            mergers.append(
                {
                    "post": post,
                    "fc1": wf,
                    "fc1_x": _ext_row(beta @ w1t + b1),
                    "fc2": get_f32(name + "linear_fc2.weight").t().to(torch.bfloat16),
                    "fc2_x": _ext_row(get_f32(name + "linear_fc2.bias")),
                }
            )
        vision["mergers"] = mergers

        # ---------------- Stage 2: Prefix (36L Qwen3-VL-4B LLM)
        tp = "model.qwenvl_with_expert.qwenvl.model.language_model."
        embed_tokens = get_bf16(tp + "embed_tokens.weight").contiguous()  # [151936, 2560]
        align_query_embs = _compute_align_query_tokens(get_f32, cfg.get("align_params") or {})

        prefix_layers: List[PrefixLayerWeights] = []
        for l in range(C.V_L):
            lp = f"{tp}layers.{l}."
            g1 = get_f32(lp + "input_layernorm.weight")
            wq = get_f32(lp + "self_attn.q_proj.weight").t()
            wk = get_f32(lp + "self_attn.k_proj.weight").t()
            wv = get_f32(lp + "self_attn.v_proj.weight").t()
            w_qkv = (torch.cat([wq, wk, wv], dim=1) * g1[:, None]).to(torch.bfloat16).contiguous()
            q_norm_w_scaled = (get_f32(lp + "self_attn.q_norm.weight") * C.V_Q_SCALE).contiguous()
            k_norm_w = get_f32(lp + "self_attn.k_norm.weight").contiguous()
            if l < C.V_L - 1:
                w_o = get_f32(lp + "self_attn.o_proj.weight").t().to(torch.bfloat16).contiguous()
                g2 = get_f32(lp + "post_attention_layernorm.weight")
                # Pack [up | gate] to match SwiGLU epilogue (slot 0 = up, slot 1 = gate -> up * silu(gate))!
                w_up = get_f32(lp + "mlp.up_proj.weight").t()
                w_gate = get_f32(lp + "mlp.gate_proj.weight").t()
                w_gu = (torch.cat([w_up, w_gate], dim=1) * g2[:, None]).to(torch.bfloat16).contiguous()
                w_down = get_f32(lp + "mlp.down_proj.weight").t().to(torch.bfloat16).contiguous()
            else:
                w_o = w_gu = w_down = None
            prefix_layers.append(PrefixLayerWeights(w_qkv, q_norm_w_scaled, k_norm_w, w_o, w_gu, w_down))

        # ---------------- Stage 3: Action Expert (36L Qwen2 Sparse-MoE AdaRMS)
        w_state_proj = pad_k_n(get_f32("model.state_proj.weight").t(), C.ACT_DIM_PAD, C.E_HIDDEN)
        b_state_proj = get_f32("model.state_proj.bias")
        w_act_in = pad_k_n(get_f32("model.action_in_proj.weight").t(), C.ACT_DIM_PAD, C.E_HIDDEN)
        b_act_in = get_f32("model.action_in_proj.bias")
        w_mlp_in_full = get_f32("model.action_time_mlp_in.weight").t()  # [1536, 768]
        w_mlp_in_act = w_mlp_in_full[: C.E_HIDDEN].contiguous()
        w_mlp_in_time = w_mlp_in_full[C.E_HIDDEN :].contiguous()
        b_mlp_in = get_f32("model.action_time_mlp_in.bias")
        w_mlp_out = get_f32("model.action_time_mlp_out.weight").t().contiguous()
        b_mlp_out = get_f32("model.action_time_mlp_out.bias")

        ep = "model.qwenvl_with_expert.qwen_expert.model."
        final_norm_w = get_f32(ep + "norm.weight")  # [768]
        w_act_out_raw = get_f32("model.action_out_proj.weight").t()  # [768, 55]
        w_act_out = pad_k_n(w_act_out_raw * final_norm_w[:, None], C.E_HIDDEN, C.ACT_DIM_PAD)
        b_act_out = pad_vec(get_f32("model.action_out_proj.bias"), C.ACT_DIM_PAD)

        expert_layers: List[ExpertLayerWeights] = []
        for l in range(C.E_L):
            lp = f"{ep}layers.{l}."
            wq = get_f32(lp + "self_attn.q_proj.weight").t() * C.E_Q_SCALE
            bq = get_f32(lp + "self_attn.q_proj.bias") * C.E_Q_SCALE
            wk = get_f32(lp + "self_attn.k_proj.weight").t()
            bk = get_f32(lp + "self_attn.k_proj.bias")
            wv = get_f32(lp + "self_attn.v_proj.weight").t()
            bv = get_f32(lp + "self_attn.v_proj.bias")
            w_qkv = torch.cat([wq, wk, wv], dim=1).to(torch.bfloat16).contiguous()
            b_qkv = torch.cat([bq, bk, bv], dim=0).contiguous()
            w_o = get_f32(lp + "self_attn.o_proj.weight").t().to(torch.bfloat16).contiguous()

            w_router = get_f32(lp + "mlp.gate.weight").t().to(torch.bfloat16).contiguous()  # [768, 32]
            eb_key = lp + "mlp.e_score_correction_bias"
            e_bias = get_f32(eb_key) if eb_key in available_keys else torch.zeros(C.MOE_NUM_EXPERTS, dtype=torch.float32)

            # Shared expert (704 -> 768 padded, [up(768)|gate(768)])
            sh_up = pad_k_n(get_f32(lp + "mlp.shared_expert.up_proj.weight").t(), C.E_HIDDEN, C.MOE_SHARED_INTER_PAD)
            sh_gate = pad_k_n(get_f32(lp + "mlp.shared_expert.gate_proj.weight").t(), C.E_HIDDEN, C.MOE_SHARED_INTER_PAD)
            w_sh_gu = torch.cat([sh_up, sh_gate], dim=1).to(torch.bfloat16).contiguous()
            w_sh_down = pad_k_n(
                get_f32(lp + "mlp.shared_expert.down_proj.weight").t(), C.MOE_SHARED_INTER_PAD, C.E_HIDDEN
            ).to(torch.bfloat16).contiguous()

            # 32 routed experts: [32, 512, 768] -> transpose to [32, 768, 512], pack [up | gate] -> [32, 768, 1024]
            e_up = get_bf16(lp + "mlp.experts.up_proj").transpose(1, 2).contiguous()
            e_gate = get_bf16(lp + "mlp.experts.gate_proj").transpose(1, 2).contiguous()
            w_moe_gu = torch.cat([e_up, e_gate], dim=2).contiguous()  # [32, 768, 1024]
            w_moe_down = get_bf16(lp + "mlp.experts.down_proj").transpose(1, 2).contiguous()  # [32, 512, 768]

            in_norm_w = get_f32(lp + "input_layernorm.weight")
            in_gamma_w = get_f32(lp + "input_layernorm.gamma.weight")
            in_gamma_b = get_f32(lp + "input_layernorm.gamma.bias")
            in_beta_w = get_f32(lp + "input_layernorm.beta.weight")
            in_beta_b = get_f32(lp + "input_layernorm.beta.bias")
            post_norm_w = get_f32(lp + "post_attention_layernorm.weight")
            post_gamma_w = get_f32(lp + "post_attention_layernorm.gamma.weight")
            post_gamma_b = get_f32(lp + "post_attention_layernorm.gamma.bias")
            post_beta_w = get_f32(lp + "post_attention_layernorm.beta.weight")
            post_beta_b = get_f32(lp + "post_attention_layernorm.beta.bias")

            expert_layers.append(
                ExpertLayerWeights(
                    w_qkv=w_qkv,
                    b_qkv=b_qkv,
                    w_o=w_o,
                    w_router=w_router,
                    e_bias=e_bias,
                    w_sh_gu=w_sh_gu,
                    w_sh_down=w_sh_down,
                    w_moe_gu=w_moe_gu,
                    w_moe_down=w_moe_down,
                    in_norm_w=in_norm_w,
                    in_gamma_w=in_gamma_w,
                    in_gamma_b=in_gamma_b,
                    in_beta_w=in_beta_w,
                    in_beta_b=in_beta_b,
                    post_norm_w=post_norm_w,
                    post_gamma_w=post_gamma_w,
                    post_gamma_b=post_gamma_b,
                    post_beta_w=post_beta_w,
                    post_beta_b=post_beta_b,
                )
            )

    return LingBotVLAv2FoldedWeights(
        repo_id=repo_or_dir,
        snapshot_dir=str(snap),
        tokenizer_json_path=str(tok_json),
        config_json=cfg,
        chunk_size=int(cfg.get("chunk_size", C.CHUNK_SIZE)),
        n_action_steps=int(cfg.get("n_action_steps", C.CHUNK_SIZE)),
        num_cameras=int(num_cams),
        default_num_steps=int(cfg.get("num_steps", C.DEFAULT_NUM_STEPS)),
        raw_action_dim=int(raw_act_dim),
        raw_state_dim=int(raw_st_dim),
        vision=vision,
        embed_tokens=embed_tokens,
        align_query_embs=align_query_embs,
        prefix_layers=prefix_layers,
        w_state_proj=w_state_proj,
        b_state_proj=b_state_proj,
        w_act_in=w_act_in,
        b_act_in=b_act_in,
        w_mlp_in_act=w_mlp_in_act,
        w_mlp_in_time=w_mlp_in_time,
        b_mlp_in=b_mlp_in,
        w_mlp_out=w_mlp_out,
        b_mlp_out=b_mlp_out,
        w_act_out=w_act_out,
        b_act_out=b_act_out,
        expert_layers=expert_layers,
        state_stats=state_stats,
        action_stats=action_stats,
    )


def pack_pair_striped_arena(
    ops_spec: Sequence[Tuple[torch.Tensor, int, int, Any]],
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Pack a sequence of matmul ops into one 8-bank striped ``[8, T_per_bank, 32, 32]`` arena."""
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    for w_kn, np_pairs, piece, col_fn in ops_spec:
        wt = w_tiles(w_kn.to(dtype))
        kt = wt.shape[0]
        assert kt % piece == 0, (kt, piece)
        nq = kt // piece
        total_pages = np_pairs * nq
        pages_per_bank = (total_pages + N_DRAM_BANKS - 1) // N_DRAM_BANKS
        pt = 2 * piece
        region = torch.zeros(N_DRAM_BANKS, pages_per_bank, pt, TILE, TILE, dtype=dtype)
        for p in range(np_pairs):
            c0 = col_fn(p, 0)
            c1 = col_fn(p, 1)
            for q in range(nq):
                g = p * nq + q
                b = g % N_DRAM_BANKS
                s = g // N_DRAM_BANKS
                k0 = q * piece
                k1 = k0 + piece
                region[b, s, 0::2] = wt[k0:k1, c0]
                region[b, s, 1::2] = wt[k0:k1, c1]
        for b in range(N_DRAM_BANKS):
            bank_chunks[b].append(region[b].reshape(-1, TILE, TILE))
    return torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
