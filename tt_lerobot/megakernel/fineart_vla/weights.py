# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Weight loader, quantile stats, and exact LeRobot FineART-VLA preprocessor/postprocessor (ZERO UMD)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from . import pe_geometry as P

T = 32


@dataclass
class SigLayer:
    wqkv: torch.Tensor
    bqkv: torch.Tensor
    wo: torch.Tensor
    bo: torch.Tensor
    ln1w: torch.Tensor
    ln1b: torch.Tensor
    ln2w: torch.Tensor
    ln2b: torch.Tensor
    wfc1: torch.Tensor
    bfc1: torch.Tensor
    wfc2: torch.Tensor
    bfc2: torch.Tensor


@dataclass
class VlmLayer:
    wqkv: torch.Tensor  # [2048, 2560] [q | k | v]
    wo: torch.Tensor  # [2048, 2048]
    wug: torch.Tensor  # [2048, 32768] [up | gate]
    wd: torch.Tensor  # [16384, 2048]
    g1: torch.Tensor  # 1 + input_layernorm.weight
    g2: torch.Tensor  # 1 + post_attention_layernorm.weight


@dataclass
class FineARTPrefixWeights:
    patch_w: torch.Tensor  # [608, 1152]
    pos_b: torch.Tensor  # [256, 1152]
    sig: List[SigLayer]
    post_w: torch.Tensor
    post_b: torch.Tensor
    proj_w: torch.Tensor  # [1152, 2048]
    proj_b: torch.Tensor
    vlm: List[VlmLayer]
    final_g: torch.Tensor  # [2048] = 1 + model.language_model.norm.weight
    embed_tokens: torch.Tensor  # [257152, 2048] bf16 (cloned anonymous RAM, UNTIED!)
    lm_head: torch.Tensor  # [257152, 2048] bf16 (cloned anonymous RAM, UNTIED!)
    eps_s: float = 1e-6
    eps_v: float = 1e-6


@dataclass
class FineARTCheckpointBundle:
    ckpt_dir: Path
    ckpt_cfg: Dict[str, Any]
    prefix: FineARTPrefixWeights
    expert_raw: Dict[str, torch.Tensor]
    projections_raw: Dict[str, torch.Tensor]


def resolve_checkpoint_dir(repo_or_path: Union[str, Path]) -> Path:
    p = Path(repo_or_path)
    if p.is_file():
        return p.parent
    if p.is_dir() and (p / "model.safetensors").exists():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(str(repo_or_path)))


def _pad_heads_out(w: torch.Tensor, heads: int, dh: int, dhp: int) -> torch.Tensor:
    k = w.shape[1]
    out = torch.zeros(heads, dhp, k, dtype=w.dtype)
    out[:, :dh] = w.reshape(heads, dh, k)
    return out.reshape(heads * dhp, k)


def _pad_heads_vec(b: torch.Tensor, heads: int, dh: int, dhp: int) -> torch.Tensor:
    out = torch.zeros(heads, dhp, dtype=b.dtype)
    out[:, :dh] = b.reshape(heads, dh)
    return out.reshape(-1)


def fold_prefix_norms(pp: FineARTPrefixWeights) -> FineARTPrefixWeights:
    one = lambda v: torch.ones_like(v)
    zero = lambda v: torch.zeros_like(v)
    sig = [
        SigLayer(
            wqkv=s.ln1w[:, None] * s.wqkv,
            bqkv=s.bqkv + s.ln1b @ s.wqkv,
            wo=s.wo,
            bo=s.bo,
            ln1w=one(s.ln1w),
            ln1b=zero(s.ln1b),
            ln2w=one(s.ln2w),
            ln2b=zero(s.ln2b),
            wfc1=s.ln2w[:, None] * s.wfc1,
            bfc1=s.bfc1 + s.ln2b @ s.wfc1,
            wfc2=s.wfc2,
            bfc2=s.bfc2,
        )
        for s in pp.sig
    ]
    vlm = [
        VlmLayer(
            wqkv=v.g1[:, None] * v.wqkv,
            wo=v.wo,
            wug=v.g2[:, None] * v.wug,
            wd=v.wd,
            g1=one(v.g1),
            g2=one(v.g2),
        )
        for v in pp.vlm
    ]
    return FineARTPrefixWeights(
        patch_w=pp.patch_w,
        pos_b=pp.pos_b,
        sig=sig,
        post_w=one(pp.post_w),
        post_b=zero(pp.post_b),
        proj_w=pp.post_w[:, None] * pp.proj_w,
        proj_b=pp.proj_b + pp.post_b @ pp.proj_w,
        vlm=vlm,
        final_g=pp.final_g,
        embed_tokens=pp.embed_tokens,
        lm_head=pp.lm_head,
        eps_s=pp.eps_s,
        eps_v=pp.eps_v,
    )


def load_fineart_weights(repo_or_path: Union[str, Path], *, fold: bool = True) -> FineARTCheckpointBundle:
    """Load official ``lerobot/FineART-VLA-subtask-midtrained`` safetensors (cloning mmaps into anonymous RAM!)."""
    ckpt_dir = resolve_checkpoint_dir(repo_or_path)
    cfg_path = ckpt_dir / "config.json"
    ckpt_cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    st_path = ckpt_dir / "model.safetensors"

    heads, dh, dhp = 16, 72, 96
    scale = 1.0 / math.sqrt(dh)

    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        if "model.paligemma_with_expert.paligemma.lm_head.weight" in keys:
            root = "model."
        elif "paligemma_with_expert.paligemma.lm_head.weight" in keys:
            root = ""
        else:
            raise KeyError(f"Unrecognized FineART-VLA safetensors layout (sample: {sorted(keys)[:5]})")

        pg_pfx = root + "paligemma_with_expert.paligemma."
        exp_pfx = root + "paligemma_with_expert.gemma_expert."

        def gf(full_key: str) -> torch.Tensor:
            return sf.get_tensor(full_key).float().clone()

        vis_pfx = pg_pfx + "model.vision_tower.vision_model."
        conv = gf(vis_pfx + "embeddings.patch_embedding.weight")  # [1152, 3, 14, 14]
        pw = conv.permute(0, 2, 3, 1).reshape(conv.shape[0], -1).T  # [588, 1152]
        patch_w = torch.zeros(P.S_KP * T, pw.shape[1])
        patch_w[: pw.shape[0]] = pw
        pos_b = gf(vis_pfx + "embeddings.position_embedding.weight") + gf(
            vis_pfx + "embeddings.patch_embedding.bias"
        )

        sig: List[SigLayer] = []
        for i in range(P.S_L):
            lp = f"{vis_pfx}encoder.layers.{i}."
            wq = _pad_heads_out(gf(lp + "self_attn.q_proj.weight"), heads, dh, dhp) * scale
            wk = _pad_heads_out(gf(lp + "self_attn.k_proj.weight"), heads, dh, dhp)
            wv = _pad_heads_out(gf(lp + "self_attn.v_proj.weight"), heads, dh, dhp)
            bq = _pad_heads_vec(gf(lp + "self_attn.q_proj.bias"), heads, dh, dhp) * scale
            bk = _pad_heads_vec(gf(lp + "self_attn.k_proj.bias"), heads, dh, dhp)
            bv = _pad_heads_vec(gf(lp + "self_attn.v_proj.bias"), heads, dh, dhp)
            wo = gf(lp + "self_attn.out_proj.weight")
            wo_p = _pad_heads_out(wo.T.contiguous(), heads, dh, dhp)
            fc1 = gf(lp + "mlp.fc1.weight").T
            wfc1 = torch.zeros(fc1.shape[0], P.S_I * T)
            wfc1[:, : fc1.shape[1]] = fc1
            bfc1 = torch.zeros(P.S_I * T)
            bfc1[: fc1.shape[1]] = gf(lp + "mlp.fc1.bias")
            fc2 = gf(lp + "mlp.fc2.weight").T
            wfc2 = torch.zeros(P.S_I * T, fc2.shape[1])
            wfc2[: fc2.shape[0]] = fc2
            sig.append(
                SigLayer(
                    wqkv=torch.cat([wq, wk, wv], 0).T.contiguous(),
                    bqkv=torch.cat([bq, bk, bv]),
                    wo=wo_p,
                    bo=gf(lp + "self_attn.out_proj.bias"),
                    ln1w=gf(lp + "layer_norm1.weight"),
                    ln1b=gf(lp + "layer_norm1.bias"),
                    ln2w=gf(lp + "layer_norm2.weight"),
                    ln2b=gf(lp + "layer_norm2.bias"),
                    wfc1=wfc1,
                    bfc1=bfc1,
                    wfc2=wfc2,
                    bfc2=gf(lp + "mlp.fc2.bias"),
                )
            )

        lm_pfx = pg_pfx + "model.language_model."
        vlm: List[VlmLayer] = []
        for i in range(P.V_L):
            lp = f"{lm_pfx}layers.{i}."
            vlm.append(
                VlmLayer(
                    wqkv=torch.cat(
                        [
                            gf(lp + "self_attn.q_proj.weight"),
                            gf(lp + "self_attn.k_proj.weight"),
                            gf(lp + "self_attn.v_proj.weight"),
                        ],
                        0,
                    ).T.contiguous(),
                    wo=gf(lp + "self_attn.o_proj.weight").T.contiguous(),
                    wug=torch.cat(
                        [gf(lp + "mlp.up_proj.weight"), gf(lp + "mlp.gate_proj.weight")], 0
                    ).T.contiguous(),
                    wd=gf(lp + "mlp.down_proj.weight").T.contiguous(),
                    g1=1.0 + gf(lp + "input_layernorm.weight"),
                    g2=1.0 + gf(lp + "post_attention_layernorm.weight"),
                )
            )

        post_w = gf(vis_pfx + "post_layernorm.weight")
        post_b = gf(vis_pfx + "post_layernorm.bias")
        proj_w = gf(pg_pfx + "model.multi_modal_projector.linear.weight").T.contiguous()
        proj_b = gf(pg_pfx + "model.multi_modal_projector.linear.bias")
        final_g = 1.0 + gf(lm_pfx + "norm.weight")

        # Keep embed_tokens and lm_head DISTINCT (untied in FineART-VLA!) and cloned into anonymous RAM!
        lm_head = sf.get_tensor(pg_pfx + "lm_head.weight").to(torch.bfloat16).contiguous().clone()
        emb_key = lm_pfx + "embed_tokens.weight"
        embed_tokens = (
            sf.get_tensor(emb_key).to(torch.bfloat16).contiguous().clone() if emb_key in keys else lm_head.clone()
        )

        # Action Expert (Gemma-300M AdaRMS) + Flow projections
        expert_raw: Dict[str, torch.Tensor] = {}
        for k in keys:
            if k.startswith(exp_pfx) and not k.endswith("lm_head.weight"):
                expert_raw[k[len(exp_pfx) :]] = sf.get_tensor(k).clone()

        proj_names = (
            "action_in_proj.weight",
            "action_in_proj.bias",
            "action_out_proj.weight",
            "action_out_proj.bias",
            "time_mlp_in.weight",
            "time_mlp_in.bias",
            "time_mlp_out.weight",
            "time_mlp_out.bias",
        )
        projections_raw: Dict[str, torch.Tensor] = {}
        for pn in proj_names:
            fk = root + pn
            if fk in keys:
                projections_raw[pn] = sf.get_tensor(fk).clone()

    prefix = FineARTPrefixWeights(
        patch_w=patch_w,
        pos_b=pos_b,
        sig=sig,
        post_w=post_w,
        post_b=post_b,
        proj_w=proj_w,
        proj_b=proj_b,
        vlm=vlm,
        final_g=final_g,
        embed_tokens=embed_tokens,
        lm_head=lm_head,
    )
    if fold:
        prefix = fold_prefix_norms(prefix)

    return FineARTCheckpointBundle(
        ckpt_dir=ckpt_dir,
        ckpt_cfg=ckpt_cfg,
        prefix=prefix,
        expert_raw=expert_raw,
        projections_raw=projections_raw,
    )


def load_normalizer_stats(ckpt_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {"pre": {}, "post": {}, "pre_config": {}, "post_config": {}}
    pre_json = ckpt_dir / "policy_preprocessor.json"
    if pre_json.exists():
        pj = json.loads(pre_json.read_text())
        for step in pj.get("steps", []):
            if step.get("registry_name") == "normalizer_processor":
                out["pre_config"] = step.get("config", {})
                sf_name = step.get("state_file")
                if sf_name and (ckpt_dir / sf_name).exists():
                    with safe_open(str(ckpt_dir / sf_name), framework="pt", device="cpu") as sf:
                        out["pre"] = {k: sf.get_tensor(k).float().clone() for k in sf.keys()}
    post_json = ckpt_dir / "policy_postprocessor.json"
    if post_json.exists():
        pj = json.loads(post_json.read_text())
        for step in pj.get("steps", []):
            if step.get("registry_name") == "unnormalizer_processor":
                out["post_config"] = step.get("config", {})
                sf_name = step.get("state_file")
                if sf_name and (ckpt_dir / sf_name).exists():
                    with safe_open(str(ckpt_dir / sf_name), framework="pt", device="cpu") as sf:
                        out["post"] = {k: sf.get_tensor(k).float().clone() for k in sf.keys()}
    return out


def resize_with_pad_torch(images: torch.Tensor, height: int = 224, width: int = 224) -> torch.Tensor:
    """Exact LeRobot / OpenPI centered resize-with-pad for ``[B, C, H, W]`` float32 in ``[0, 1]``."""
    if images.ndim == 3:
        images = images.unsqueeze(0)
    _, _, cur_h, cur_w = images.shape
    if cur_h == height and cur_w == width:
        return images
    ratio = max(cur_w / width, cur_h / height)
    rh = int(cur_h / ratio)
    rw = int(cur_w / ratio)
    resized = F.interpolate(images, size=(rh, rw), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
    pad_h0, rem_h = divmod(height - rh, 2)
    pad_w0, rem_w = divmod(width - rw, 2)
    return F.pad(resized, (pad_w0, pad_w0 + rem_w, pad_h0, pad_h0 + rem_h), mode="constant", value=0.0)


def discretize_state_str(state_norm: torch.Tensor) -> str:
    """Exact FineART-VLA / PI0.5 256-bin state discretization."""
    arr = state_norm.detach().cpu().numpy()
    disc = np.digitize(arr, bins=np.linspace(-1.0, 1.0, 256 + 1)[:-1]) - 1
    return " ".join(str(int(x)) for x in disc.reshape(-1).tolist())


class FineARTVLAPreprocessor:
    """Exact standalone LeRobot FineART-VLA pre/post-processor (QUANTILES norm + recipe prompts + <loc> tokenizer)."""

    def __init__(
        self,
        ckpt_dir: Union[str, Path],
        *,
        ckpt_cfg: Optional[Dict[str, Any]] = None,
        tokenizer_name: str = "google/paligemma-3b-pt-224",
    ) -> None:
        from transformers import AutoTokenizer

        self.ckpt_dir = Path(ckpt_dir)
        cfg = ckpt_cfg if ckpt_cfg is not None else json.loads((self.ckpt_dir / "config.json").read_text())
        self.image_size = int(cfg.get("image_resolution", [224, 224])[0])
        self.tokenizer_max_length = int(cfg.get("tokenizer_max_length", 128))
        self.action_dim = int(cfg.get("output_features", {}).get("action", {}).get("shape", [14])[0])
        self.state_dim = int(cfg.get("input_features", {}).get("observation.state", {}).get("shape", [14])[0])
        self.fast_skip_tokens = int(cfg.get("fast_skip_tokens", 128))

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if "<loc0000>" not in getattr(self.tokenizer, "added_tokens_encoder", {}):
            self.tokenizer.add_tokens([f"<loc{i:04d}>" for i in range(1024)])
        self.eos_token_id = int(self.tokenizer.eos_token_id)
        self.bos_token_id = int(self.tokenizer.bos_token_id)
        self.pad_token_id = int(self.tokenizer.pad_token_id)

        stats = load_normalizer_stats(self.ckpt_dir)
        pre = stats.get("pre", {})
        post = stats.get("post", {})
        pre_cfg = stats.get("pre_config", {})
        post_cfg = stats.get("post_config", {})
        self.eps = float(pre_cfg.get("eps", 1e-8))
        self.state_norm_mode = str(pre_cfg.get("norm_map", {}).get("STATE", "QUANTILES")).upper()
        self.action_norm_mode = str(post_cfg.get("norm_map", {}).get("ACTION", "QUANTILES")).upper()

        self.state_q01 = pre.get("observation.state.q01")
        self.state_q99 = pre.get("observation.state.q99")
        self.state_mean = pre.get("observation.state.mean")
        self.state_std = pre.get("observation.state.std")

        self.action_q01 = post.get("action.q01", pre.get("action.q01"))
        self.action_q99 = post.get("action.q99", pre.get("action.q99"))
        self.action_mean = post.get("action.mean", pre.get("action.mean"))
        self.action_std = post.get("action.std", pre.get("action.std"))

        self._hl_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    def preprocess_image(self, rgb: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Convert uint8/float RGB image -> ``[1, 3, 224, 224]`` float32 in ``[-1, 1]``."""
        t = torch.as_tensor(rgb)
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1).unsqueeze(0)
        elif t.ndim == 3 and t.shape[0] == 3:
            t = t.unsqueeze(0)
        elif t.ndim == 4 and t.shape[-1] == 3:
            t = t.permute(0, 3, 1, 2)
        if t.dtype == torch.uint8:
            t = t.float().mul_(1.0 / 255.0)
        else:
            t = t.float()
            if float(t.max()) > 1.5:
                t = t * (1.0 / 255.0)
            elif float(t.min()) < -0.1:
                # Already in [-1, 1]
                if tuple(t.shape[-2:]) == (self.image_size, self.image_size):
                    return t.contiguous()
                t = (t + 1.0) * 0.5
        t = resize_with_pad_torch(t, self.image_size, self.image_size)
        return (t * 2.0 - 1.0).contiguous()

    def preprocess_images_batch(self, images_rgb: Sequence[Union[np.ndarray, torch.Tensor]]) -> torch.Tensor:
        """Batch-preprocess N RGB cameras -> ``[N, 3, 224, 224]`` float32 in ``[-1, 1]``."""
        if len(images_rgb) > 1:
            arrs = [torch.as_tensor(np.array(im, copy=True) if isinstance(im, np.ndarray) and not im.flags.writeable else im) for im in images_rgb]
            if all(a.ndim == 3 and a.shape == arrs[0].shape and a.dtype == arrs[0].dtype for a in arrs):
                t = torch.stack(arrs, dim=0)
                if t.shape[-1] == 3:
                    t = t.permute(0, 3, 1, 2)
                if t.dtype == torch.uint8:
                    t = t.float().mul_(1.0 / 255.0)
                else:
                    t = t.float()
                    if float(t.max()) > 1.5:
                        t = t.mul_(1.0 / 255.0)
                    elif float(t.min()) < -0.1:
                        if tuple(t.shape[-2:]) == (self.image_size, self.image_size):
                            return t.contiguous()
                        t = (t + 1.0) * 0.5
                t = resize_with_pad_torch(t, self.image_size, self.image_size)
                return t.mul_(2.0).sub_(1.0).contiguous()
        return torch.cat([self.preprocess_image(im) for im in images_rgb], dim=0)

    def normalize_state(self, state: Union[np.ndarray, torch.Tensor, Sequence[float]]) -> torch.Tensor:
        """Normalize 14D ALOHA state using checkpoint's exact QUANTILES (or MEAN_STD) stats."""
        s = torch.as_tensor(state, dtype=torch.float32).reshape(-1).clone()
        if self.state_norm_mode == "QUANTILES" and self.state_q01 is not None and self.state_q99 is not None:
            d = min(s.numel(), self.state_q01.numel())
            denom = self.state_q99[:d] - self.state_q01[:d]
            denom = torch.where(denom == 0, torch.full_like(denom, self.eps), denom)
            s[:d] = 2.0 * (s[:d] - self.state_q01[:d]) / denom - 1.0
        elif self.state_norm_mode == "MEAN_STD" and self.state_mean is not None and self.state_std is not None:
            d = min(s.numel(), self.state_mean.numel())
            s[:d] = (s[:d] - self.state_mean[:d]) / (self.state_std[:d] + self.eps)
        return s

    def tokenize_high_level(self, task: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """System 2 subtask prompt: ``User: {task}\\nAssistant:`` -> ``(tokens [1, L], mask [1, L] bool)``."""
        cached = self._hl_cache.get(task)
        if cached is not None:
            return cached
        prompt = f"User: {task}\nAssistant:"
        enc = self.tokenizer(
            prompt,
            max_length=self.tokenizer_max_length,
            padding="max_length",
            truncation=True,
            padding_side="right",
            return_tensors="pt",
        )
        res = (enc["input_ids"].long(), enc["attention_mask"].bool())
        if len(self._hl_cache) < 256:
            self._hl_cache[task] = res
        return res

    def tokenize_low_level(
        self,
        subtask: str,
        state: Optional[Union[np.ndarray, torch.Tensor, Sequence[float]]] = None,
        *,
        state_already_normalized: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """System 1 action prompt: ``User: {subtask}, State: {disc_state};\\n`` -> ``(tokens [1, L], mask [1, L])``."""
        if state is not None:
            s_norm = torch.as_tensor(state, dtype=torch.float32).reshape(-1) if state_already_normalized else self.normalize_state(state)
            state_str = discretize_state_str(s_norm)
            prompt = f"User: {subtask}, State: {state_str};\n"
        else:
            prompt = f"User: {subtask}\n"
        enc = self.tokenizer(
            prompt,
            max_length=self.tokenizer_max_length,
            padding="max_length",
            truncation=True,
            padding_side="right",
            return_tensors="pt",
        )
        return enc["input_ids"].long(), enc["attention_mask"].bool()

    def decode_subtask(self, token_ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(token_ids), skip_special_tokens=True).strip()

    def postprocess_actions(self, actions_norm: torch.Tensor) -> np.ndarray:
        """Slice ``[:action_dim]`` and QUANTILES (or MEAN_STD) unnormalize -> ``[H, action_dim]`` float32 numpy."""
        a = actions_norm.detach().float().cpu()
        if a.ndim == 3:
            a = a[0]
        a = a[:, : self.action_dim].clone()
        if self.action_norm_mode == "QUANTILES" and self.action_q01 is not None and self.action_q99 is not None:
            d = min(a.shape[-1], self.action_q01.numel())
            denom = self.action_q99[:d] - self.action_q01[:d]
            denom = torch.where(denom == 0, torch.full_like(denom, self.eps), denom)
            a[:, :d] = (a[:, :d] + 1.0) * denom * 0.5 + self.action_q01[:d]
        elif self.action_norm_mode == "MEAN_STD" and self.action_mean is not None and self.action_std is not None:
            d = min(a.shape[-1], self.action_mean.numel())
            a[:, :d] = a[:, :d] * (self.action_std[:d] + self.eps) + self.action_mean[:d]
        return a.numpy().astype(np.float32, copy=False)
