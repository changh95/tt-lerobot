# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Self-contained modular persistent Blackhole megakernel for Pi-0 (``lerobot/pi0_base``, ``lerobot/pi0_libero_finetuned_v044``).

Runs the entire ``sample_actions`` pipeline as 3 persistent ``ttnn.generic_op`` programs captured in ONE Metal trace
per prompt bucket (``32 / 64 / 128 / 224`` tokens):
  - Stage 1 (``VISION``):     27-layer SigLIP-SO400M + multimodal projector
  - Stage 2 (``PREFIX``):     18-layer PaliGemma-2B prefill -> 18 bfp8 K/V caches
  - Stage 3 (``PI0_EXPERT``): 18-layer Gemma-300M denoising loop (standard GemmaRMSNorm, step-invariant shared
    weight arenas, causal-masked state row 0 + fused ``action_time_mlp`` rows ``1..H``, runtime ``num_steps`` & ``dt``)
"""

from __future__ import annotations

import time
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from ..common import (
    CompiledPreset,
    PersistentBufferRegistry,
    RuntimeRequest,
    f32_bits,
    open_megakernel_device,
)
from . import geometry as G
from . import pe_geometry as P
from . import presets as PS
from . import profile as PROFILE
from .arena import PI0ArenaBuilder, to_device_layout
from .host_model import (
    MASK_NEG,
    attention_inputs_pi0,
    pi0_expert_params,
    precompute_rope_cos_sin,
)
from .pe_host import im2col_patches, prefix_params, prefix_valid_mask, vlm_key_mask
from .pe_program import PREFIX_OPS, VISION_OPS, PrefixEngineProgram, PrefixTensors, kernel_digest
from .program import PI0ExpertMegakernel
from .weights import load_categorized_weights, load_normalizer_stats

PATCH_FEATURES = 608


def round_up(x: int, m: int = G.TILE) -> int:
    return ((int(x) + m - 1) // m) * m


def resize_with_pad_torch(images: torch.Tensor, height: int = 224, width: int = 224) -> torch.Tensor:
    """Exact OpenPI / LeRobot centered resize-with-pad for ``[B, C, H, W]`` float32 in ``[0, 1]``."""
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


class PI0Preprocessor:
    """Exact LeRobot Pi-0 preprocessor & postprocessor (images, prompt tokenization, MEAN_STD state/action stats)."""

    def __init__(
        self,
        checkpoint_dir: Union[str, Path],
        *,
        tokenizer_name: str = "google/paligemma-3b-pt-224",
        tokenizer_max_length: int = 48,
        image_size: int = 224,
        max_state_dim: int = 32,
        action_dim: int = 7,
    ) -> None:
        from transformers import AutoTokenizer

        self.checkpoint_dir = Path(checkpoint_dir)
        self.image_size = int(image_size)
        self.max_state_dim = int(max_state_dim)
        self.action_dim = int(action_dim)
        self.tokenizer_max_length = int(tokenizer_max_length)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self._tok_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

        stats = load_normalizer_stats(self.checkpoint_dir)
        pre = stats.get("pre", {})
        post = stats.get("post", {})
        self.eps = float(stats.get("pre_config", {}).get("eps", 1e-8))
        self.state_mean = pre.get("observation.state.mean")
        self.state_std = pre.get("observation.state.std")
        self.action_mean = post.get("action.mean", pre.get("action.mean"))
        self.action_std = post.get("action.std", pre.get("action.std"))

    def preprocess_image(self, rgb: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Convert uint8 ``[H, W, 3]`` or float ``[0, 1]``/``[C, H, W]`` RGB to ``[1, 3, 224, 224]`` in ``[-1, 1]``."""
        t = torch.as_tensor(rgb)
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1).unsqueeze(0)
        elif t.ndim == 3 and t.shape[0] == 3:
            t = t.unsqueeze(0)
        elif t.ndim == 4 and t.shape[-1] == 3:
            t = t.permute(0, 3, 1, 2)
        if t.dtype == torch.uint8:
            t = t.float() * (1.0 / 255.0)
        else:
            t = t.float()
            if float(t.max()) > 1.5:
                t = t * (1.0 / 255.0)
        t = resize_with_pad_torch(t, self.image_size, self.image_size)
        return (t * 2.0 - 1.0).contiguous()

    def preprocess_images_batch(self, images_rgb: Sequence[Union[np.ndarray, torch.Tensor]]) -> torch.Tensor:
        """Fast batched preprocessing for N RGB cameras -> ``[N, 3, 224, 224]`` float32 in ``[-1, 1]``."""
        if len(images_rgb) > 1:
            arrs = [torch.as_tensor(im) for im in images_rgb]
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
                t = resize_with_pad_torch(t, self.image_size, self.image_size)
                return t.mul_(2.0).sub_(1.0).contiguous()
        return torch.cat([self.preprocess_image(im) for im in images_rgb], dim=0)

    def tokenize(self, prompt: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pi0NewLineProcessor + PaliGemma right-padded tokenization -> ``(tokens [1, L], mask [1, L] bool)``."""
        text = prompt if prompt.endswith("\n") else f"{prompt}\n"
        cached = self._tok_cache.get(text)
        if cached is not None:
            return cached
        enc = self.tokenizer(
            text,
            max_length=self.tokenizer_max_length,
            truncation=True,
            padding="max_length",
            padding_side="right",
            return_tensors="pt",
        )
        res = (enc["input_ids"].long(), enc["attention_mask"].bool())
        self._tok_cache[text] = res
        return res

    def preprocess_state(self, state: Union[np.ndarray, torch.Tensor, Sequence[float]]) -> torch.Tensor:
        """Normalize state with MEAN_STD (if stats present) and zero-pad to ``max_state_dim`` -> ``[1, 32]``."""
        s = torch.as_tensor(state, dtype=torch.float32).reshape(-1)
        if self.state_mean is not None and self.state_std is not None:
            d = min(s.numel(), self.state_mean.numel())
            s = s.clone()
            s[:d] = (s[:d] - self.state_mean[:d]) / (self.state_std[:d] + self.eps)
        if s.numel() < self.max_state_dim:
            s = F.pad(s, (0, self.max_state_dim - s.numel()))
        return s[: self.max_state_dim].reshape(1, self.max_state_dim).contiguous()

    def postprocess_actions(self, actions: torch.Tensor) -> np.ndarray:
        """Slice ``[:action_dim]`` and MEAN_STD unnormalize -> ``[H, action_dim]`` float32 numpy array."""
        a = actions.detach().float().cpu()
        if a.ndim == 3:
            a = a[0]
        a = a[:, : self.action_dim].clone()
        if self.action_mean is not None and self.action_std is not None:
            d = min(a.shape[-1], self.action_mean.numel())
            a[:, :d] = a[:, :d] * (self.action_std[:d] + self.eps) + self.action_mean[:d]
        return a.numpy().astype(np.float32, copy=False)


class _PresetPrograms:
    def __init__(self, preset: PS.Preset, visions: List[PrefixEngineProgram], prefix: PrefixEngineProgram, expert: PI0ExpertMegakernel):
        self.preset = preset
        self.visions = list(visions)
        self.prefix = prefix
        self.expert = expert


_LIVE: "weakref.WeakSet[PI0Megakernel]" = weakref.WeakSet()


class PI0Megakernel:
    """Modular persistent Blackhole megakernel for Pi-0 with sealed persistent buffers & Metal trace replay."""

    def __init__(
        self,
        weights_repo_or_path: Union[str, Path],
        *,
        device: Any = None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        num_cameras: int = 2,
        action_horizon: Optional[int] = None,
        num_steps: Optional[int] = None,
        prompt_buckets: Optional[Sequence[int]] = None,
        kv_dram: Optional[bool] = None,
    ) -> None:
        import ttnn

        self.weights_repo = str(weights_repo_or_path)
        self.ckpt_dir, self.ckpt_cfg, cat = load_categorized_weights(weights_repo_or_path)

        self.cameras = int(num_cameras)
        self.horizon = int(action_horizon if action_horizon is not None else self.ckpt_cfg.get("chunk_size", 50))
        self.action_dim = int(self.ckpt_cfg.get("max_action_dim", 32))
        self.num_steps = int(num_steps if num_steps is not None else self.ckpt_cfg.get("num_inference_steps", 10))
        self.suffix_rows = round_up(1 + self.horizon, G.TILE)  # row 0 = state, rows 1..H = actions

        why = G.megakernel_refusal(self.num_steps, self.horizon)
        if why is not None:
            raise RuntimeError(f"pi0 megakernel refused: {why}")
        if self.cameras not in PS.CAMERAS:
            raise RuntimeError(f"Unsupported num_cameras={self.cameras} (supported: {PS.CAMERAS})")
        if self.action_dim != 32:
            raise RuntimeError(f"Unsupported max_action_dim={self.action_dim} (compiled for 32)")

        self._owns_device = device is None
        self.device = open_megakernel_device(device_id=device_id, dispatch=dispatch) if device is None else device
        self._closed = False
        self._traces: Dict[Tuple[int, int, int], int] = {}
        self._l1_at_capture: Optional[Tuple[int, int, int]] = None
        self._inputs_key = None
        self._tok_key = None
        self._h0_wc_steps = self.num_steps
        self._h0_wc_cache: Dict[int, Any] = {}
        self._ctrl_host = torch.zeros(1, 16, dtype=torch.int32)
        self._noise_pad = torch.zeros(1, self.suffix_rows, 32, dtype=torch.bfloat16)
        self._st_tile = torch.zeros(1, 32, 32, dtype=torch.bfloat16)
        self.registry = PersistentBufferRegistry()

        all_presets = PS.presets_for(self.cameras, self.suffix_rows)
        if prompt_buckets is not None:
            wanted = set(int(x) for x in prompt_buckets)
            self.presets = [p for p in all_presets if p.prompt_len in wanted]
            if not self.presets:
                raise ValueError(f"No matching prompt_buckets={prompt_buckets} in {[p.prompt_len for p in all_presets]}")
        else:
            self.presets = all_presets
        self.kv_dram = PS.kv_in_dram(self.presets) if kv_dram is None else bool(kv_dram)
        _LIVE.add(self)

        # Build host params (folded step-invariant weights)
        self.exp_params = pi0_expert_params(
            cat["action_expert"],
            cat["pi0_projections"],
            eps=1e-6,
            min_period=float(self.ckpt_cfg.get("min_period", 4e-3)),
            max_period=float(self.ckpt_cfg.get("max_period", 4.0)),
        )
        pre_params = prefix_params(cat)
        # Clone embed_tokens into anonymous RAM to avoid Linux 7.0 + TT-KMD 2.9.0 MAP_PRIVATE RO-pin stall
        embed_t = cat["vlm_language"]["model.embed_tokens.weight"].detach().to(torch.bfloat16).clone().contiguous()
        self.embed_tokens = self.registry.register(
            "embed_tokens",
            ttnn.from_torch(embed_t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device),
        )
        del embed_t, cat

        self._rope = precompute_rope_cos_sin(head_dim=256, max_seq_len=2048, base=10000.0)

        # Allocate ALL persistent L1 & DRAM buffers at max preset size BEFORE any trace capture
        l1, dram = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
        s = self.suffix_rows
        cache_len = max(p.cache_rows for p in self.presets)
        cache_shape = [1, 1, cache_len, 256]

        self.noise = self.registry.register(
            "noise",
            ttnn.from_torch(torch.zeros(1, s, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=l1),
        )
        self.state_in = self.registry.register(
            "state_in",
            ttnn.from_torch(torch.zeros(1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=l1),
        )
        self.kv_caches: List[Tuple[Any, Any]] = []
        kv_mem = dram if self.kv_dram else l1
        for li in range(G.N_LAYERS):
            k_t = self.registry.register(
                f"kv_k_{li}",
                ttnn.zeros(cache_shape, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=kv_mem),
            )
            v_t = self.registry.register(
                f"kv_v_{li}",
                ttnn.zeros(cache_shape, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=kv_mem),
            )
            self.kv_caches.append((k_t, v_t))

        self.tables = tuple(
            self.registry.register(
                f"rope_{name}",
                ttnn.from_torch(torch.zeros(1, 1, s, 256), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=l1),
            )
            for name in ("cosq", "sinq", "cosk", "sink")
        )
        self.out = self.registry.register(
            "out",
            ttnn.allocate_tensor_on_device(ttnn.Shape([1, s, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, l1),
        )
        self.mask_width = max(p.prefix_keys for p in self.presets) + s
        self.exp_mask = self.registry.register(
            "exp_mask",
            ttnn.from_torch(
                torch.zeros(1, 1, s, self.mask_width),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=dram,
            ),
        )

        self.alloc_ps = PS.alloc_pshape(self.presets)
        self.prefix_tensors = PrefixTensors(self.device, pre_params, self.alloc_ps, embed=self.embed_tokens)
        for idx, t in enumerate(self.prefix_tensors.all()):
            if t is not None and t is not self.embed_tokens:
                self.registry.register(f"prefix_{idx}", t)

        # Build shared step-invariant expert weight arenas ONCE across all presets & all N steps
        experts: Dict[Tuple[int, int, int], PI0ExpertMegakernel] = {}
        first_exp: Optional[PI0ExpertMegakernel] = None
        for p in self.presets:
            exp = PI0ExpertMegakernel(
                self.device,
                self.exp_params,
                p.shape,
                num_steps=self.num_steps,
                arenas=None if first_exp is None else (first_exp.w8, first_exp.w16, first_exp.h0_wc, first_exp.consts, first_exp.owner_side, first_exp.ctrl),
                kv_dram=self.kv_dram,
            )
            if first_exp is None:
                first_exp = exp
                self.registry.register("expert_w8", exp.w8)
                self.registry.register("expert_w16", exp.w16)
                self.registry.register("expert_h0_wc", exp.h0_wc)
                self.registry.register("expert_consts", exp.consts)
                self.registry.register("expert_owner_side", exp.owner_side)
                self.registry.register("expert_ctrl", exp.ctrl)
            self.registry.register(f"expert_dbg_{p.name}", exp.dbg)
            experts[p.key] = exp
        self._arena_builder = PI0ArenaBuilder(self.exp_params, self.presets[0].shape)

        self.programs: Dict[Tuple[int, int, int], _PresetPrograms] = {}
        for p in self.presets:
            visions = [
                PrefixEngineProgram(self.device, experts[p.key], self.prefix_tensors, p.pshape, VISION_OPS, group=g)
                for g in P.vision_groups(p.pshape.img)
            ]
            pref = PrefixEngineProgram(self.device, experts[p.key], self.prefix_tensors, p.pshape, PREFIX_OPS)
            for vi, vp in enumerate(visions):
                self.registry.register(f"times_vis_{p.name}_{vi}", vp.times)
            self.registry.register(f"times_pre_{p.name}", pref.times)
            self.programs[p.key] = _PresetPrograms(p, visions, pref, experts[p.key])

        self.kernel_digest = kernel_digest()
        self.default_noise = torch.randn(1, self.horizon, self.action_dim)

        # Build LeRobot-compatible preprocessor/postprocessor from checkpoint metadata
        out_action_dim = int(self.ckpt_cfg.get("output_features", {}).get("action", {}).get("shape", [7])[0])
        self.preprocessor = PI0Preprocessor(
            self.ckpt_dir,
            tokenizer_max_length=int(self.ckpt_cfg.get("tokenizer_max_length", 48)),
            image_size=int(self.ckpt_cfg.get("image_resolution", [224, 224])[0]),
            max_state_dim=int(self.ckpt_cfg.get("max_state_dim", 32)),
            action_dim=out_action_dim,
        )

    @property
    def compiled_presets(self) -> List[CompiledPreset]:
        return [p.to_compiled_preset() for p in self.presets]

    def l1_signature(self) -> Tuple[int, int, int]:
        import ttnn

        mv = ttnn.get_memory_view(self.device, ttnn.BufferType.L1)
        return (
            int(mv.total_bytes_allocated_per_bank),
            int(mv.largest_contiguous_bytes_free_per_bank),
            len(mv.block_table),
        )

    def preset_for(self, n_tokens: int, prompt_bucket: Optional[int] = None) -> PS.Preset:
        for p in self.presets:
            if prompt_bucket is None and p.prompt_len >= n_tokens:
                return p
            if p.prompt_len == prompt_bucket:
                if n_tokens > prompt_bucket:
                    raise RuntimeError(f"prompt_bucket={prompt_bucket} cannot hold {n_tokens} real tokens")
                return p
        raise RuntimeError(f"No compiled preset for n_tokens={n_tokens}, prompt_bucket={prompt_bucket}")

    def _update_h0_wc_if_needed(self, num_steps: int) -> None:
        """Update fixed-address H0 time-bias arena and 64B DRAM ctrl_buf in place (ZERO trace recapture!)."""
        import ttnn

        steps = int(num_steps)
        if steps == self._h0_wc_steps:
            return
        if not 1 <= steps <= G.N_STEPS:
            raise ValueError(f"num_steps={steps} outside 1..{G.N_STEPS}")
        host_wc = self._h0_wc_cache.get(steps)
        if host_wc is None:
            awc = self._arena_builder.build_h0_wc(steps)
            host_wc = ttnn.from_torch(to_device_layout(awc).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            self._h0_wc_cache[steps] = host_wc
        ttnn.copy_host_to_device_tensor(host_wc, self.registry.get("expert_h0_wc"))
        dt_u32 = f32_bits(-1.0 / float(steps))
        self._ctrl_host[0, 0] = G.N_LAYERS * steps
        self._ctrl_host[0, 1] = dt_u32 if dt_u32 < (1 << 31) else dt_u32 - (1 << 32)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(self._ctrl_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self.registry.get("expert_ctrl"),
        )
        self._h0_wc_steps = steps

    def write_inputs(
        self,
        *,
        preset: PS.Preset,
        images: Union[torch.Tensor, Sequence[torch.Tensor]],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state: torch.Tensor,
        noise: torch.Tensor,
    ) -> None:
        """Write per-request host tensors into fixed-address device buffers (pre-allocated host staging)."""
        import ttnn

        self._check_open()
        t = self.prefix_tensors

        def write(x, dtype, layout, dev):
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(x.contiguous(), dtype=dtype, layout=layout), dev)

        def pad_last(x, n, value):
            return F.pad(x, (0, n - x.shape[-1]), value=value) if x.shape[-1] < n else x[..., :n]

        # 1. Camera im2col patches [cameras*256, 608]
        if isinstance(images, torch.Tensor) and images.ndim == 4:
            pixels = images.to(torch.bfloat16) if images.dtype != torch.bfloat16 else images
        else:
            pixels = torch.cat([img.reshape(1, *img.shape[-3:]).to(torch.bfloat16) for img in images], dim=0)
        im2 = im2col_patches(pixels, 14, pad_to=PATCH_FEATURES).reshape(self.cameras * 256, PATCH_FEATURES)
        if im2.shape[0] < t.im2col.shape[0]:
            im2 = F.pad(im2, (0, 0, 0, t.im2col.shape[0] - im2.shape[0]))
        write(im2, ttnn.bfloat16, ttnn.TILE_LAYOUT, t.im2col)

        # 2. Prompt tokens [1, ntok] uint32 ROW_MAJOR (cached across identical prompts)
        toks = lang_tokens.reshape(1, -1).to(torch.int32)
        lmask = lang_masks.reshape(1, -1).bool()
        pad_t = preset.prompt_len - toks.shape[1]
        toks_b = F.pad(toks, (0, pad_t)) if pad_t > 0 else toks[:, : preset.prompt_len]
        lmask_b = F.pad(lmask, (0, pad_t)) if pad_t > 0 else lmask[:, : preset.prompt_len]
        tok_key = (preset.key, toks_b.numpy().tobytes())
        if tok_key != self._tok_key:
            write(pad_last(toks_b, t.ps.ntok, 0), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, t.tokens)
            self._tok_key = tok_key

        # 3. Noise [1, S, 32]: row 0 = 0 (state slot), rows 1..H = action noise, rows H+1..S-1 = 0
        self._noise_pad[0, 1 : 1 + self.horizon, :].copy_(noise.reshape(1, self.horizon, 32)[0])
        write(self._noise_pad, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.noise)

        # 4. State tile [1, 32, 32]: row 0 = padded normalized state [32], rows 1..31 = 0
        self._st_tile[0, 0, :].copy_(state.reshape(-1)[:32])
        write(self._st_tile, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.state_in)

        # 5. Prefix key mask + exact 2D state/action expert mask + RoPE tables (cached per (preset, valid))
        valid = prefix_valid_mask(self.cameras, lmask_b)
        key = (preset.key, valid.numpy().tobytes())
        if key != self._inputs_key:
            vmask = vlm_key_mask(valid.reshape(-1), preset.pshape)
            write(pad_last(vmask, t.ps.ptv * 32, MASK_NEG).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT, t.vmask)
            cos, sin = self._rope
            att = attention_inputs_pi0(
                valid,
                action_horizon=self.horizon,
                suffix_rows=self.suffix_rows,
                prefix_keys=preset.prefix_keys,
                cos=cos,
                sin=sin,
                scale=1.0 / 16.0,
            )
            exp_mask = pad_last(att["exp_mask"], self.mask_width, MASK_NEG)
            write(exp_mask.to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.exp_mask)
            for name, dev in zip(("cosq", "sinq", "cosk", "sink"), self.tables):
                write(att[name].to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev)
            self._inputs_key = key

    def forward_device(self, key: Tuple[int, int, int], *, num_steps: Optional[int] = None) -> Any:
        steps = self.num_steps if num_steps is None else int(num_steps)
        pr = self.programs[key]
        args = (self.kv_caches, self.exp_mask, self.tables, self.noise, self.state_in, self.out)
        for v in pr.visions:
            v.run(*args)
        pr.prefix.run(*args)
        pr.expert.run(*args, ngen=G.N_LAYERS * steps, dt_bits=f32_bits(-1.0 / float(steps)))
        return self.out

    def capture(self, key: Tuple[int, int, int], *, num_steps: Optional[int] = None) -> None:
        import ttnn

        self._check_open()
        steps = self.num_steps if num_steps is None else int(num_steps)
        self._update_h0_wc_if_needed(steps)
        if key in self._traces:
            return
        self.registry.seal()
        self.forward_device(key, num_steps=steps)
        ttnn.synchronize_device(self.device)
        trace_id = ttnn.begin_trace_capture(self.device, cq_id=0)
        try:
            self.forward_device(key, num_steps=steps)
        except BaseException:
            ttnn.end_trace_capture(self.device, trace_id, cq_id=0)
            ttnn.release_trace(self.device, trace_id)
            raise
        ttnn.end_trace_capture(self.device, trace_id, cq_id=0)
        ttnn.synchronize_device(self.device)
        sig = self.l1_signature()
        if self._l1_at_capture is not None and sig != self._l1_at_capture:
            ttnn.release_trace(self.device, trace_id)
            raise RuntimeError(f"L1 state changed between trace captures: {self._l1_at_capture} -> {sig}")
        self._traces[key] = trace_id
        self._l1_at_capture = sig

    def warmup(self, prompt_lens: Optional[Sequence[int]] = None, *, num_steps: Optional[int] = None) -> None:
        import ttnn

        steps = self.num_steps if num_steps is None else int(num_steps)
        self._update_h0_wc_if_needed(steps)
        keys = [p.key for p in self.presets if prompt_lens is None or p.prompt_len in prompt_lens]
        # Compile all requested presets eagerly first, then seal and capture traces
        for key in keys:
            if key not in self._traces:
                self.forward_device(key, num_steps=steps)
        ttnn.synchronize_device(self.device)
        for key in keys:
            self.capture(key, num_steps=steps)

    def replay(self, key: Tuple[int, int, int], *, num_steps: Optional[int] = None) -> Any:
        import ttnn

        self._check_open()
        if num_steps is not None:
            self._update_h0_wc_if_needed(int(num_steps))
        self.registry.verify()
        ttnn.execute_trace(self.device, self._traces[key], cq_id=0, blocking=True)
        return self.out

    def sample_actions(
        self,
        images: Union[torch.Tensor, Sequence[torch.Tensor]],
        lang_tokens: torch.Tensor,
        lang_masks: Optional[torch.Tensor],
        state: torch.Tensor,
        *,
        noise: Optional[torch.Tensor] = None,
        request: Optional[RuntimeRequest] = None,
        prompt_bucket: Optional[int] = None,
        num_steps: Optional[int] = None,
        return_latency_ms: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, float]]:
        """Run end-to-end 3-stage persistent megakernel -> normalized actions ``[1, H, 32]`` fp32."""
        import ttnn

        req_steps = int(num_steps if num_steps is not None else (request.num_steps if request is not None else self.num_steps))
        req_bucket = prompt_bucket if prompt_bucket is not None else (request.prompt_bucket if request is not None and request.prompt_bucket > 0 else None)

        tokens = torch.as_tensor(lang_tokens).reshape(1, -1)
        lmask = (tokens != 0) if lang_masks is None else torch.as_tensor(lang_masks).reshape(1, -1).bool()
        n_lang = int(lmask.sum())
        if not bool(lmask[0, :n_lang].all()):
            raise ValueError("lang_masks must be right-padded (all real tokens first)")
        preset = self.preset_for(n_lang, req_bucket)

        if noise is None:
            if request is not None and request.seed is not None:
                gen = torch.Generator().manual_seed(int(request.seed))
                noise_t = torch.randn(1, self.horizon, self.action_dim, generator=gen)
            else:
                noise_t = self.default_noise
        else:
            noise_t = torch.as_tensor(noise, dtype=torch.float32)

        self._update_h0_wc_if_needed(req_steps)
        self.capture(preset.key, num_steps=req_steps)

        t0 = time.perf_counter()
        self.write_inputs(
            preset=preset,
            images=images,
            lang_tokens=tokens,
            lang_masks=lmask,
            state=state,
            noise=noise_t,
        )
        out_dev = self.replay(preset.key, num_steps=req_steps)
        out_host = ttnn.to_torch(out_dev).float()
        lat_ms = (time.perf_counter() - t0) * 1000.0

        actions = out_host[:, 1 : 1 + self.horizon, :].contiguous()
        if return_latency_ms:
            return actions, lat_ms
        return actions

    def predict(
        self,
        images_rgb: Sequence[Union[np.ndarray, torch.Tensor]],
        prompt: str,
        state: Union[np.ndarray, torch.Tensor, Sequence[float]],
        *,
        seed: Optional[int] = None,
        num_steps: Optional[int] = None,
        prompt_bucket: Optional[int] = None,
    ) -> Tuple[np.ndarray, float, int]:
        """High-level policy API: raw RGB images + prompt + 8D state -> ``(unnormalized [H, 7], infer_ms, prompt_bucket)``."""
        imgs = self.preprocessor.preprocess_images_batch(images_rgb)
        toks, mask = self.preprocessor.tokenize(prompt)
        st = self.preprocessor.preprocess_state(state)
        n_lang = int(mask.sum())
        preset = self.preset_for(n_lang, prompt_bucket)
        steps = int(num_steps if num_steps is not None else self.num_steps)
        req = RuntimeRequest(
            num_steps=steps,
            dt=-1.0 / float(steps),
            prompt_bucket=preset.prompt_len,
            seed=seed,
        )
        raw_actions, lat_ms = self.sample_actions(
            imgs,
            toks,
            mask,
            st,
            request=req,
            return_latency_ms=True,
        )
        return self.preprocessor.postprocess_actions(raw_actions), lat_ms, preset.prompt_len

    def benchmark_preset_replay(
        self,
        prompt_lens: Optional[Sequence[int]] = None,
        *,
        n_warmup: int = 3,
        n_iters: int = 20,
        num_steps: Optional[int] = None,
    ) -> List[Tuple[str, float, float, float]]:
        """Measure pure Metal trace replay latency (median, p10, p90 ms) across prompt buckets."""
        steps = self.num_steps if num_steps is None else int(num_steps)
        self.warmup(prompt_lens, num_steps=steps)
        results: List[Tuple[str, float, float, float]] = []
        for p in self.presets:
            if prompt_lens is not None and p.prompt_len not in prompt_lens:
                continue
            for _ in range(n_warmup):
                self.replay(p.key, num_steps=steps)
            lats = []
            for _ in range(n_iters):
                t0 = time.perf_counter()
                self.replay(p.key, num_steps=steps)
                lats.append((time.perf_counter() - t0) * 1000.0)
            arr = np.asarray(lats, dtype=np.float64)
            results.append(
                (
                    p.name,
                    round(float(np.median(arr)), 2),
                    round(float(np.percentile(arr, 10)), 2),
                    round(float(np.percentile(arr, 90)), 2),
                )
            )
        return results

    def info(self) -> Dict[str, Any]:
        return {
            "model": "pi0-base-p150",
            "weights_repo": self.weights_repo,
            "dispatch_profile": PROFILE.NAME,
            "dispatch_mode": PROFILE.DISPATCH,
            "worker_grid": f"{P.NCOL}x{P.GRID_Y}",
            "num_cameras": self.cameras,
            "action_horizon": self.horizon,
            "suffix_bucket": self.suffix_rows,
            "prompt_buckets": [p.prompt_len for p in self.presets],
            "default_num_steps": self.num_steps,
            "kv_placement": "DRAM" if self.kv_dram else "L1",
            "kernel_digest": self.kernel_digest,
            "compiled_presets": [p.name for p in self.presets],
        }

    def release_trace(self) -> None:
        import ttnn

        for tid in self._traces.values():
            try:
                ttnn.release_trace(self.device, tid)
            except Exception:
                pass
        self._traces.clear()
        self._l1_at_capture = None

    def close(self) -> None:
        import ttnn

        if self._closed:
            return
        self.release_trace()
        self.registry.deallocate_all()
        if self._owns_device and self.device is not None:
            try:
                ttnn.close_device(self.device)
            finally:
                self.device = None
        self._closed = True
        _LIVE.discard(self)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("PI0Megakernel is closed")

    def __enter__(self) -> "PI0Megakernel":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
