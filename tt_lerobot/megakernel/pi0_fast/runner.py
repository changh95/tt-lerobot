# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end ``PI0FastPolicy`` preprocessing, FAST DCT detokenization, and postprocessing runner."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.fftpack import idct

from .model import PI0FastMegakernel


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
        from lerobot.policies.pi0_fast import PI0FastConfig
        from lerobot.policies.pi0_fast.processor_pi0_fast import make_pi0_fast_pre_post_processors_from_pretrained
        from lerobot.utils.hub import split_hub_reference
        from transformers import AutoProcessor, AutoTokenizer

        self.weights_repo = str(weights_repo_or_dir)
        self.cfg = PI0FastConfig.from_pretrained(self.weights_repo)
        self.cfg.device = "cpu"
        self.cfg.compile_model = False
        self.cfg.trust_remote_code = bool(trust_remote_code)

        # Load exact pretrained preprocessor & postprocessor (CPU)
        self.preprocessor, self.postprocessor = make_pi0_fast_pre_post_processors_from_pretrained(
            self.cfg,
            self.weights_repo,
            preprocessor_overrides={"device_processor": {"device": "cpu"}},
        )

        # Load PaliGemma tokenizer + FAST action detokenizer
        act_repo, act_rev = split_hub_reference(self.cfg.action_tokenizer_name)
        self.action_tokenizer = AutoProcessor.from_pretrained(
            act_repo, trust_remote_code=True, revision=act_rev, code_revision=act_rev
        )
        txt_repo, txt_rev = split_hub_reference(self.cfg.text_tokenizer_name)
        self.text_tokenizer = AutoTokenizer.from_pretrained(
            txt_repo,
            trust_remote_code=True,
            add_eos_token=True,
            add_bos_token=False,
            revision=txt_rev,
            code_revision=txt_rev,
        )

        self.bos_token_id = int(self.text_tokenizer.bos_token_id)
        self.stop_token_id = int(self.text_tokenizer.convert_tokens_to_ids("|"))
        self.action_prefix_ids = self.text_tokenizer.encode("Action: ", add_special_tokens=False)
        self.action_prefix_tokens = self.text_tokenizer.convert_ids_to_tokens(self.action_prefix_ids)
        self.action_dim = int(self.cfg.output_features["action"].shape[0])
        self.action_horizon = int(self.cfg.n_action_steps)
        self.max_decoding_steps = int(max_decoding_steps)

        self.megakernel = PI0FastMegakernel(
            device,
            self.weights_repo,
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
        from lerobot.policies.common.vla_utils import resize_with_pad_torch

        if len(rgb_list) > 1 and all(r.shape == rgb_list[0].shape for r in rgb_list):
            t = torch.from_numpy(np.stack([np.ascontiguousarray(r) for r in rgb_list], axis=0)).float().mul_(1.0 / 255.0)
            if tuple(t.shape[1:3]) != tuple(self.cfg.image_resolution):
                t = resize_with_pad_torch(t, *self.cfg.image_resolution)
            return t.mul_(2.0).sub_(1.0).permute(0, 3, 1, 2).contiguous()

        out: List[torch.Tensor] = []
        for rgb in rgb_list:
            t = torch.from_numpy(np.ascontiguousarray(rgb)).float().unsqueeze(0).mul_(1.0 / 255.0)
            if tuple(t.shape[1:3]) != tuple(self.cfg.image_resolution):
                t = resize_with_pad_torch(t, *self.cfg.image_resolution)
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
