# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end ``PI0FastPolicy`` preprocessing, FAST DCT detokenization, and postprocessing runner."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from scipy.fftpack import idct

from .model import PI0FastMegakernel


def _split_hub_reference(ref: str) -> Tuple[str, Optional[str]]:
    if "@" in ref and not Path(ref).exists():
        repo, rev = ref.split("@", 1)
        return repo, rev or None
    return ref, None


def _resolve_repo_dir(repo_or_dir: str | Path, *, revision: Optional[str] = None, allow_patterns: Optional[List[str]] = None) -> Path:
    p = Path(repo_or_dir)
    if p.is_dir():
        return p.resolve()
    from huggingface_hub import snapshot_download

    kw: Dict[str, Any] = {"repo_id": str(repo_or_dir)}
    if revision is not None:
        kw["revision"] = revision
    if allow_patterns is not None:
        kw["allow_patterns"] = allow_patterns
    token = os.environ.get("HF_TOKEN")
    if token:
        kw["token"] = token
    try:
        return Path(snapshot_download(**kw, local_files_only=True)).resolve()
    except Exception:
        return Path(snapshot_download(**kw)).resolve()


def _resize_with_pad_torch(
    images: torch.Tensor,
    height: int,
    width: int,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Exact OpenPI / LeRobot centered resize-with-pad for ``[*b, h, w, c]`` or ``[*b, c, h, w]``."""
    if images.shape[-1] <= 4:
        channels_last = True
        if images.dim() == 3:
            images = images.unsqueeze(0)
        images = images.permute(0, 3, 1, 2)
    else:
        channels_last = False
        if images.dim() == 3:
            images = images.unsqueeze(0)

    _, _, cur_height, cur_width = images.shape
    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)

    resized_images = F.interpolate(
        images,
        size=(resized_height, resized_width),
        mode=mode,
        align_corners=False if mode == "bilinear" else None,
    )
    if images.dtype == torch.uint8:
        resized_images = torch.round(resized_images).clamp(0, 255).to(torch.uint8)
    elif images.dtype == torch.float32:
        resized_images = resized_images.clamp(0.0, 1.0)
    else:
        raise ValueError(f"Unsupported image dtype: {images.dtype}")

    pad_h0, remainder_h = divmod(height - resized_height, 2)
    pad_h1 = pad_h0 + remainder_h
    pad_w0, remainder_w = divmod(width - resized_width, 2)
    pad_w1 = pad_w0 + remainder_w

    constant_value = 0 if images.dtype == torch.uint8 else 0.0
    padded_images = F.pad(
        resized_images,
        (pad_w0, pad_w1, pad_h0, pad_h1),
        mode="constant",
        value=constant_value,
    )
    if channels_last:
        padded_images = padded_images.permute(0, 2, 3, 1)
    return padded_images


def _load_safetensors_stats(path: Path) -> Dict[str, Dict[str, torch.Tensor]]:
    grouped: Dict[str, Dict[str, torch.Tensor]] = {}
    if not path.is_file():
        return grouped
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for k in f.keys():
            feat, stat = k.rsplit(".", 1)
            grouped.setdefault(feat, {})[stat] = f.get_tensor(k).float().clone()
    return grouped


def _apply_norm_transform(
    tensor: torch.Tensor,
    stats: Optional[Dict[str, torch.Tensor]],
    norm_mode: str,
    *,
    eps: float = 1e-8,
    inverse: bool = False,
) -> torch.Tensor:
    mode = str(norm_mode).upper()
    if mode == "IDENTITY" or not stats:
        return tensor
    t = tensor.float()
    if mode == "MEAN_STD":
        mean = stats["mean"].to(device=t.device, dtype=t.dtype)
        std = stats["std"].to(device=t.device, dtype=t.dtype)
        if inverse:
            return t * std + mean
        return (t - mean) / (std + eps)
    if mode == "MIN_MAX":
        lo = stats["min"].to(device=t.device, dtype=t.dtype)
        hi = stats["max"].to(device=t.device, dtype=t.dtype)
        denom = torch.where((hi - lo) == 0, torch.tensor(eps, device=t.device, dtype=t.dtype), hi - lo)
        if inverse:
            return (t + 1.0) / 2.0 * denom + lo
        return 2.0 * (t - lo) / denom - 1.0
    if mode == "QUANTILES":
        lo = stats["q01"].to(device=t.device, dtype=t.dtype)
        hi = stats["q99"].to(device=t.device, dtype=t.dtype)
        denom = torch.where((hi - lo) == 0, torch.tensor(eps, device=t.device, dtype=t.dtype), hi - lo)
        if inverse:
            return (t + 1.0) * denom / 2.0 + lo
        return 2.0 * (t - lo) / denom - 1.0
    if mode == "QUANTILE10":
        lo = stats["q10"].to(device=t.device, dtype=t.dtype)
        hi = stats["q90"].to(device=t.device, dtype=t.dtype)
        denom = torch.where((hi - lo) == 0, torch.tensor(eps, device=t.device, dtype=t.dtype), hi - lo)
        if inverse:
            return (t + 1.0) * denom / 2.0 + lo
        return 2.0 * (t - lo) / denom - 1.0
    raise ValueError(f"Unsupported normalization mode: {norm_mode!r}")


@dataclass
class _FastActionTokenizer:
    """Offline-safe FAST BPE action detokenizer loaded directly from ``processor_config.json`` + ``bpe_tokenizer``."""

    bpe_tokenizer: Any
    scale: float
    min_token: int
    vocab_size: int


def _load_fast_action_tokenizer(repo_or_dir: str, revision: Optional[str] = None) -> _FastActionTokenizer:
    from transformers import PreTrainedTokenizerFast

    snap = _resolve_repo_dir(
        repo_or_dir,
        revision=revision,
        allow_patterns=["processor_config.json", "bpe_tokenizer/*"],
    )
    pcfg = json.loads((snap / "processor_config.json").read_text())
    bpe_file = snap / "bpe_tokenizer" / "tokenizer.json"
    if not bpe_file.is_file():
        bpe_file = snap / "tokenizer.json"
    bpe_tok = PreTrainedTokenizerFast(
        tokenizer_file=str(bpe_file),
        clean_up_tokenization_spaces=False,
    )
    return _FastActionTokenizer(
        bpe_tokenizer=bpe_tok,
        scale=float(pcfg.get("scale", 10.0)),
        min_token=int(pcfg.get("min_token", 0)),
        vocab_size=int(pcfg.get("vocab_size", 1024)),
    )


class _SelfContainedPI0FastPreprocessor:
    """Zero-``lerobot`` mirror of LeRobot's ``policy_preprocessor.json`` pipeline for ``pi0_fast``."""

    def __init__(
        self,
        ckpt_dir: Path,
        prompt_tokenizer: Any,
        *,
        default_max_length: int = 200,
    ) -> None:
        self.prompt_tokenizer = prompt_tokenizer
        self.state_stats: Optional[Dict[str, torch.Tensor]] = None
        self.state_norm_mode: str = "MEAN_STD"
        self.eps: float = 1e-8
        self.max_length: int = int(default_max_length)
        self.padding_side: str = "right"
        self.padding: str = "max_length"
        self.truncation: bool = True
        self.task_key: str = "task"
        self._bins = np.linspace(-1.0, 1.0, 256 + 1)[:-1]

        pre_json = ckpt_dir / "policy_preprocessor.json"
        if pre_json.is_file():
            pre_cfg = json.loads(pre_json.read_text())
            for step in pre_cfg.get("steps", []):
                rname = step.get("registry_name")
                scfg = step.get("config", {})
                if rname == "normalizer_processor":
                    self.eps = float(scfg.get("eps", 1e-8))
                    self.state_norm_mode = str(scfg.get("norm_map", {}).get("STATE", "MEAN_STD"))
                    sf = step.get("state_file")
                    if sf:
                        stats = _load_safetensors_stats(ckpt_dir / sf)
                        self.state_stats = stats.get("observation.state")
                elif rname == "tokenizer_processor":
                    self.max_length = int(scfg.get("max_length", self.max_length))
                    self.padding_side = str(scfg.get("padding_side", "right"))
                    self.padding = str(scfg.get("padding", "max_length"))
                    self.truncation = bool(scfg.get("truncation", True))
                    self.task_key = str(scfg.get("task_key", "task"))

    def __call__(self, raw_batch: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(raw_batch)
        state = torch.as_tensor(raw_batch["observation.state"], dtype=torch.float32)
        if state.ndim == 1:
            state = state.unsqueeze(0)
        state_norm = _apply_norm_transform(state, self.state_stats, self.state_norm_mode, eps=self.eps, inverse=False)
        discretized = np.asarray(np.digitize(state_norm.cpu().numpy(), bins=self._bins)) - 1

        tasks_raw = raw_batch[self.task_key]
        tasks = [tasks_raw] if isinstance(tasks_raw, str) else list(tasks_raw)
        full_prompts = []
        for i, task in enumerate(tasks):
            cleaned_text = str(task).strip().replace("_", " ").replace("\n", " ")
            state_str = " ".join(map(str, discretized[i]))
            full_prompts.append(f"Task: {cleaned_text}, State: {state_str};\n")

        enc = self.prompt_tokenizer(
            full_prompts,
            max_length=self.max_length,
            truncation=self.truncation,
            padding=self.padding,
            padding_side=self.padding_side,
            return_tensors="pt",
        )
        out["observation.language.tokens"] = enc["input_ids"].long()
        out["observation.language.attention_mask"] = enc["attention_mask"].bool()
        return out


class _SelfContainedPI0FastPostprocessor:
    """Zero-``lerobot`` mirror of LeRobot's ``policy_postprocessor.json`` unnormalizer for ``pi0_fast``."""

    def __init__(self, ckpt_dir: Path) -> None:
        self.action_stats: Optional[Dict[str, torch.Tensor]] = None
        self.action_norm_mode: str = "MEAN_STD"
        self.eps: float = 1e-8

        post_json = ckpt_dir / "policy_postprocessor.json"
        if post_json.is_file():
            post_cfg = json.loads(post_json.read_text())
            for step in post_cfg.get("steps", []):
                if step.get("registry_name") == "unnormalizer_processor":
                    scfg = step.get("config", {})
                    self.eps = float(scfg.get("eps", 1e-8))
                    self.action_norm_mode = str(scfg.get("norm_map", {}).get("ACTION", "MEAN_STD"))
                    sf = step.get("state_file")
                    if sf:
                        stats = _load_safetensors_stats(ckpt_dir / sf)
                        self.action_stats = stats.get("action")

    def __call__(self, actions: torch.Tensor) -> torch.Tensor:
        t = torch.as_tensor(actions, dtype=torch.float32)
        return _apply_norm_transform(t, self.action_stats, self.action_norm_mode, eps=self.eps, inverse=True)


class PI0FastPolicyRunner:
    """Wraps ``PI0FastMegakernel`` with exact ``lerobot/pi0fast-libero`` pre/postprocessors & FAST detokenizer."""

    def __init__(
        self,
        device,
        weights_repo_or_dir: str | Path = "lerobot/pi0fast-libero",
        *,
        num_cameras: int = 2,
        dispatch: Optional[str] = None,
        max_decoding_steps: int = 64,
        full_vocab_lm_head: bool = False,
        prompt_buckets: Sequence[int] = (32, 64, 128, 224),
        trust_remote_code: bool = True,
    ):
        from transformers import AutoTokenizer

        self.weights_repo = str(weights_repo_or_dir)
        self.ckpt_dir = _resolve_repo_dir(
            self.weights_repo,
            allow_patterns=["*.json", "*.safetensors"],
        )
        raw_cfg = json.loads((self.ckpt_dir / "config.json").read_text())
        out_feats = {
            k: SimpleNamespace(shape=tuple(v.get("shape", ())), type=v.get("type"))
            for k, v in raw_cfg.get("output_features", {}).items()
        }
        self.cfg = SimpleNamespace(
            device="cpu",
            compile_model=False,
            trust_remote_code=bool(trust_remote_code),
            image_resolution=tuple(raw_cfg.get("image_resolution", (224, 224))),
            n_action_steps=int(raw_cfg.get("n_action_steps", raw_cfg.get("chunk_size", 10))),
            chunk_size=int(raw_cfg.get("chunk_size", 10)),
            max_state_dim=int(raw_cfg.get("max_state_dim", 32)),
            max_action_dim=int(raw_cfg.get("max_action_dim", 32)),
            tokenizer_max_length=int(raw_cfg.get("tokenizer_max_length", 200)),
            text_tokenizer_name=str(raw_cfg.get("text_tokenizer_name", "google/paligemma-3b-pt-224")),
            action_tokenizer_name=str(raw_cfg.get("action_tokenizer_name", "physical-intelligence/fast")),
            fast_skip_tokens=int(raw_cfg.get("fast_skip_tokens", 128)),
            output_features=out_feats,
        )

        # Load PaliGemma tokenizer + offline-safe FAST BPE action detokenizer (zero lerobot dependency!)
        act_repo, act_rev = _split_hub_reference(self.cfg.action_tokenizer_name)
        self.action_tokenizer = _load_fast_action_tokenizer(act_repo, revision=act_rev)

        txt_repo, txt_rev = _split_hub_reference(self.cfg.text_tokenizer_name)
        txt_dir = _resolve_repo_dir(
            txt_repo,
            revision=txt_rev,
            allow_patterns=["*.json", "*.model", "*.txt", "*.jinja"],
        )
        self.text_tokenizer = AutoTokenizer.from_pretrained(
            str(txt_dir),
            add_eos_token=True,
            add_bos_token=False,
            local_files_only=True,
        )
        self._prompt_tokenizer = AutoTokenizer.from_pretrained(
            str(txt_dir),
            add_bos_token=True,
            add_eos_token=False,
            local_files_only=True,
        )

        # Build exact pretrained preprocessor & postprocessor (CPU, offline-safe)
        self.preprocessor = _SelfContainedPI0FastPreprocessor(
            self.ckpt_dir,
            self._prompt_tokenizer,
            default_max_length=self.cfg.tokenizer_max_length,
        )
        self.postprocessor = _SelfContainedPI0FastPostprocessor(self.ckpt_dir)

        self.bos_token_id = int(self.text_tokenizer.bos_token_id)
        self.stop_token_id = int(self.text_tokenizer.convert_tokens_to_ids("|"))
        self.action_prefix_ids = self.text_tokenizer.encode("Action: ", add_special_tokens=False)
        self.action_prefix_tokens = self.text_tokenizer.convert_ids_to_tokens(self.action_prefix_ids)
        self.action_dim = int(self.cfg.output_features["action"].shape[0])
        self.action_horizon = int(self.cfg.n_action_steps)
        self.max_decoding_steps = int(max_decoding_steps)

        self.megakernel = PI0FastMegakernel(
            device,
            self.ckpt_dir,
            num_cameras=num_cameras,
            dispatch=dispatch,
            bos_token_id=self.bos_token_id,
            stop_token_id=self.stop_token_id,
            fast_skip_tokens=int(self.cfg.fast_skip_tokens),
            action_vocab_size=max(1024, int(self.action_tokenizer.vocab_size)),
            full_vocab_lm_head=full_vocab_lm_head,
            prompt_buckets=prompt_buckets,
        )

    def warmup(self, prompt_buckets: Optional[Sequence[int]] = None) -> None:
        self.megakernel.warmup(prompt_buckets=prompt_buckets)

    def detokenize_actions(self, token_ids: Sequence[int]) -> torch.Tensor:
        """Exact mirror of ``PI0FastPolicy.detokenize_actions`` -> ``[action_horizon, action_dim]`` normalized."""
        tok_strs = self.text_tokenizer.convert_ids_to_tokens(list(token_ids))
        if "|" in tok_strs:
            tok_strs = tok_strs[: tok_strs.index("|")]

        pfx = self.action_prefix_tokens
        plen = len(pfx)
        i = 0
        while i <= len(tok_strs) - plen:
            if tok_strs[i : i + plen] == pfx:
                tok_strs = tok_strs[:i] + tok_strs[i + plen :]
            else:
                i += 1

        raw_ids = self.text_tokenizer.convert_tokens_to_ids(tok_strs)
        act_ids = [
            int(self.text_tokenizer.vocab_size) - 1 - int(self.cfg.fast_skip_tokens) - int(t) for t in raw_ids
        ]

        try:
            decoded_str = self.action_tokenizer.bpe_tokenizer.decode(act_ids)
            dct = np.array(list(map(ord, decoded_str)), dtype=np.float64) + float(self.action_tokenizer.min_token)
            expected = self.action_horizon * self.action_dim
            diff = expected - dct.shape[0]
            if diff < 0:
                dct = dct[:expected]
            elif diff > 0:
                dct = np.pad(dct, (0, diff), mode="constant", constant_values=0.0)
            dct = dct.reshape(self.action_horizon, self.action_dim)
        except Exception as e:
            logging.warning("FAST detokenization fallback to zeros (%s), raw_ids=%s", e, raw_ids[:16])
            dct = np.zeros((self.action_horizon, self.action_dim), dtype=np.float64)

        actions = idct(dct / float(self.action_tokenizer.scale), axis=0, norm="ortho")
        return torch.from_numpy(actions.astype(np.float32))

    def preprocess_images_rgb_uint8(self, rgb_list: Sequence[np.ndarray]) -> List[torch.Tensor]:
        """Convert ``[H, W, 3]`` uint8 RGB images -> list of ``[1, 3, 224, 224]`` float32 in ``[-1, 1]``."""
        batched = self.preprocess_images_batch_uint8(rgb_list)
        return [batched[i : i + 1] for i in range(batched.shape[0])]

    def preprocess_images_batch_uint8(self, rgb_list: Sequence[np.ndarray]) -> torch.Tensor:
        """Fast single-pass batched preprocessing: ``N x [H, W, 3]`` uint8 -> ``[N, 3, 224, 224]`` float32 in ``[-1, 1]``."""
        if len(rgb_list) > 1 and all(r.shape == rgb_list[0].shape for r in rgb_list):
            t = torch.from_numpy(np.stack([np.ascontiguousarray(r) for r in rgb_list], axis=0)).float().mul_(1.0 / 255.0)
            if tuple(t.shape[1:3]) != tuple(self.cfg.image_resolution):
                t = _resize_with_pad_torch(t, *self.cfg.image_resolution)
            return t.mul_(2.0).sub_(1.0).permute(0, 3, 1, 2).contiguous()

        out: List[torch.Tensor] = []
        for rgb in rgb_list:
            t = torch.from_numpy(np.ascontiguousarray(rgb)).float().unsqueeze(0).mul_(1.0 / 255.0)
            if tuple(t.shape[1:3]) != tuple(self.cfg.image_resolution):
                t = _resize_with_pad_torch(t, *self.cfg.image_resolution)
            out.append(t.mul_(2.0).sub_(1.0).permute(0, 3, 1, 2).contiguous())
        return torch.cat(out, dim=0)

    def tokenize_state_and_task(self, state: np.ndarray, instruction: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run LeRobot state normalization + discretization + PaliGemma tokenization WITHOUT redundant image preprocessing."""
        raw_batch = {
            "observation.state": torch.from_numpy(np.asarray(state, dtype=np.float32)),
            "task": str(instruction),
        }
        batch = self.preprocessor(raw_batch)
        return batch["observation.language.tokens"], batch["observation.language.attention_mask"]

    def predict_libero_chunk_with_info(
        self,
        obs_dict: Dict[str, Any],
        *,
        prompt_bucket: Optional[int] = None,
        temperature: float = 0.0,
        max_decoding_steps: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Full end-to-end LIBERO prediction returning ``(unnormalized [H, 7], timing_info_dict)``."""
        t_e2e0 = time.perf_counter()
        agent_rgb = obs_dict["agentview_rgb"]
        wrist_rgb = obs_dict["wrist_rgb"]
        state = np.asarray(obs_dict["state"], dtype=np.float32)
        instruction = str(obs_dict["instruction"])

        # Single-pass preprocessing (zero duplicate image conversions!)
        toks, msks = self.tokenize_state_and_task(state, instruction)
        imgs = self.preprocess_images_batch_uint8([agent_rgb, wrist_rgb])

        gen_ids, info = self.megakernel.generate_tokens(
            imgs,
            toks,
            msks,
            max_decoding_steps=self.max_decoding_steps if max_decoding_steps is None else int(max_decoding_steps),
            temperature=temperature,
            prompt_bucket=prompt_bucket,
        )
        norm_actions = self.detokenize_actions(gen_ids)
        unnorm = self.postprocessor(norm_actions)
        if isinstance(unnorm, torch.Tensor):
            chunk_np = unnorm.detach().cpu().numpy().astype(np.float32)
        else:
            chunk_np = np.asarray(unnorm, dtype=np.float32)
        info["e2e_ms"] = round((time.perf_counter() - t_e2e0) * 1000.0, 3)
        return chunk_np, info

    def predict_libero_chunk(
        self,
        obs_dict: Dict[str, Any],
        *,
        prompt_bucket: Optional[int] = None,
        temperature: float = 0.0,
    ) -> Tuple[np.ndarray, float]:
        """Callback matching ``tt_lerobot.megakernel.libero_demo.run_libero_spatial_closed_loop_demo``.

        Returns ``(unnormalized_action_chunk [H, 7] float32, device_latency_ms float)``.
        """
        chunk_np, info = self.predict_libero_chunk_with_info(
            obs_dict, prompt_bucket=prompt_bucket, temperature=temperature
        )
        return chunk_np, float(info["device_ms"])

    def close(self) -> None:
        self.megakernel.close()

    def __enter__(self) -> "PI0FastPolicyRunner":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
