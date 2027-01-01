"""``LingBotVAMegakernel``: Modular persistent Blackhole megakernel for LingBot-VA (30L Wan2.2 Video-Action DiT).

Four modular persistent ``ttnn.generic_op`` stages sharing ONE 4.50 GB bfp8 30-layer weight arena
and ONE 1.84 GB head-first streaming KV cache, captured in sealed Metal traces:
  1. ``LVA_VIDEO_LOOP``    : multi-step CFG Video latent denoising + clean t=0 pred-KV cache update
  2. ``LVA_ACTION_LOOP``   : multi-step Action denoising
  3. ``LVA_VIDEO_COMMIT``  : 1-pass real observed keyframe video KV-cache commit (B=2 CFG)
  4. ``LVA_ACTION_COMMIT`` : 1-pass executed action KV-cache commit (B=2 CFG)

Dynamic runtime parameters (``num_video_steps``, ``num_action_steps``, ``guidance_scale``,
``snr_shift``, ``action_snr_shift``, ``active_kv_tiles``, ``kv_write_slot``, ``is_first_chunk``)
live in fixed-address ``CTRL_BUF`` / ``MOD_TAB``, enabling zero-recompile, zero-recapture trace replay!
"""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    TILE,
    open_megakernel_device,
    resolve_dispatch_profile,
)
from . import config as C
from .dit_program import WanDiTStageProgram, WanDiTWeightsOnDevice, build_ctrl_tensor
from .vae_program import (
    CTRL_WORDS as VAE_CTRL_WORDS,
    LingBotVAVAEEncProgram,
    LingBotVAVAEOnDevice,
    load_wan_vae3d_encoder_weights,
    preprocess_and_pack_vae_input,
    unpack_vae_output,
)
from .weights import LingBotVAFoldedWeights, load_lingbot_va_weights, resolve_frozen_wan_path


@dataclass
class LingBotVAChunkPrediction:
    actions: np.ndarray  # [n_steps, 7] unnormalized float32 (12 on chunk 0, 16 on chunk >= 1)
    actions_norm: np.ndarray  # [n_steps, 7] model-normalized float32
    actions_full_norm: torch.Tensor  # [1, 30, 4, 4, 1] fp32 for KV feedback
    video_latents: torch.Tensor  # [1, 48, 4, 8, 16] fp32
    is_first_chunk: bool
    frame_st_id: int
    num_video_steps: int
    num_action_steps: int
    device_ms: float
    kv_commit_ms: float
    video_ms: float
    action_ms: float
    vae_ms: float
    total_ms: float


class _KVCacheManager:
    """Exact 5-tile interleaved ring KV-cache manager matching ``WanAttention`` (``attn_window=30``)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total_committed: int = 0
        self.pred_vid_slot: Optional[int] = None

    def _base_committed_codes(
        self, *, exclude_vid_slot: Optional[int] = None, exclude_act_slot: Optional[int] = None
    ) -> List[int]:
        codes = [0] * C.MAX_KV_TILES
        n_active_chunks = min(self.total_committed, C.MAX_COMMITTED_CHUNKS)
        for slot_i in range(n_active_chunks):
            base_t = slot_i * C.TILES_PER_COMMITTED_CHUNK
            if exclude_vid_slot != slot_i:
                for k in range(C.VID_MT_SINGLE):
                    codes[base_t + k] = 1
            if exclude_act_slot != slot_i:
                codes[base_t + C.VID_MT_SINGLE] = 2
        return codes

    def plan_video_denoise(self) -> Tuple[int, int, List[int]]:
        """Return ``(write_slot, active_kv_tiles, kv_codes[80])`` for Video Loop."""
        if self.total_committed < C.MAX_COMMITTED_CHUNKS:
            write_slot = self.total_committed * C.TILES_PER_COMMITTED_CHUNK
            active_kv = write_slot + C.VID_MT_SINGLE
            codes = self._base_committed_codes()
        else:
            oldest = self.total_committed % C.MAX_COMMITTED_CHUNKS
            write_slot = C.MAX_COMMITTED_CHUNKS * C.TILES_PER_COMMITTED_CHUNK  # 75
            active_kv = write_slot + C.VID_MT_SINGLE  # 79
            codes = self._base_committed_codes(exclude_vid_slot=oldest)
        for k in range(C.VID_MT_SINGLE):
            codes[write_slot + k] = 1
        self.pred_vid_slot = write_slot
        return write_slot, active_kv, codes

    def plan_action_denoise(self) -> Tuple[int, int, List[int]]:
        """Return ``(write_slot, active_kv_tiles, kv_codes[80])`` for Action Loop."""
        assert self.pred_vid_slot is not None
        if self.total_committed < C.MAX_COMMITTED_CHUNKS:
            write_slot = self.pred_vid_slot + C.VID_MT_SINGLE
            active_kv = write_slot + 1
            codes = self._base_committed_codes()
        else:
            oldest = self.total_committed % C.MAX_COMMITTED_CHUNKS
            write_slot = C.MAX_COMMITTED_CHUNKS * C.TILES_PER_COMMITTED_CHUNK + C.VID_MT_SINGLE  # 79
            active_kv = C.MAX_KV_TILES  # 80
            codes = self._base_committed_codes(exclude_vid_slot=oldest, exclude_act_slot=oldest)
        for k in range(C.VID_MT_SINGLE):
            codes[self.pred_vid_slot + k] = 1
        codes[write_slot] = 2
        return write_slot, active_kv, codes

    def plan_video_commit(self) -> Tuple[int, int, List[int]]:
        """Clear pred cache and plan 1-pass real Video KV commit (``update_cache=2``)."""
        self.pred_vid_slot = None
        ring_idx = self.total_committed % C.MAX_COMMITTED_CHUNKS
        write_slot = ring_idx * C.TILES_PER_COMMITTED_CHUNK
        if self.total_committed < C.MAX_COMMITTED_CHUNKS:
            active_kv = write_slot + C.VID_MT_SINGLE
            codes = self._base_committed_codes()
        else:
            active_kv = C.MAX_COMMITTED_CHUNKS * C.TILES_PER_COMMITTED_CHUNK  # 75
            codes = self._base_committed_codes(exclude_vid_slot=ring_idx, exclude_act_slot=ring_idx)
        for k in range(C.VID_MT_SINGLE):
            codes[write_slot + k] = 1
        return write_slot, active_kv, codes

    def plan_action_commit(self) -> Tuple[int, int, List[int]]:
        """Plan 1-pass executed Action KV commit right after video commit (``update_cache=2``)."""
        ring_idx = self.total_committed % C.MAX_COMMITTED_CHUNKS
        vid_slot = ring_idx * C.TILES_PER_COMMITTED_CHUNK
        write_slot = vid_slot + C.VID_MT_SINGLE
        if self.total_committed < C.MAX_COMMITTED_CHUNKS:
            active_kv = write_slot + 1
            codes = self._base_committed_codes()
        else:
            active_kv = C.MAX_COMMITTED_CHUNKS * C.TILES_PER_COMMITTED_CHUNK  # 75
            codes = self._base_committed_codes(exclude_vid_slot=ring_idx, exclude_act_slot=ring_idx)
        for k in range(C.VID_MT_SINGLE):
            codes[vid_slot + k] = 1
        codes[write_slot] = 2
        self.total_committed += 1
        return write_slot, active_kv, codes


class LingBotVAMegakernel:
    """Modular persistent Blackhole megakernel policy for LingBot-VA."""

    def __init__(
        self,
        device,
        weights: LingBotVAFoldedWeights,
        *,
        num_video_steps: int = C.DEFAULT_VIDEO_STEPS,
        num_action_steps: int = C.DEFAULT_ACTION_STEPS,
        guidance_scale: float = C.DEFAULT_GUIDANCE_SCALE,
        snr_shift: float = C.DEFAULT_SNR_SHIFT,
        action_snr_shift: float = C.DEFAULT_ACTION_SNR_SHIFT,
        mm_fidelity: Optional[int] = None,
        att_fidelity: Optional[int] = None,
        dispatch: Optional[str] = None,
        load_frozen: bool = True,
        warmup: bool = True,
    ) -> None:
        self.device = device
        self.weights = weights
        self.profile_name, self.dispatch_mode, self.grid_x = resolve_dispatch_profile(dispatch)
        self.grid_y = 10

        env_mf = os.environ.get("LVA_MM_FID")
        env_af = os.environ.get("LVA_ATT_FID")
        self.mm_fidelity = int(mm_fidelity if mm_fidelity is not None else (env_mf if env_mf else 0))
        self.att_fidelity = int(att_fidelity if att_fidelity is not None else (env_af if env_af else 0))

        self.preset = C.make_preset(
            grid_x=self.grid_x,
            grid_y=self.grid_y,
            num_cameras=C.NUM_CAMERAS,
            mm_fidelity=self.mm_fidelity,
            att_fidelity=self.att_fidelity,
        )
        self.kernel_digest = C.lingbot_va_kernel_digest()

        # Runtime settings (mutable via reconfigure_runtime with ZERO recompile & ZERO trace recapture!)
        self.num_video_steps = int(num_video_steps)
        self.num_action_steps = int(num_action_steps)
        self.guidance_scale = float(guidance_scale)
        self.snr_shift = float(snr_shift)
        self.action_snr_shift = float(action_snr_shift)

        # Allocate EVERY persistent buffer BEFORE any Metal trace capture!
        self.registry = PersistentBufferRegistry()
        self.shared = WanDiTWeightsOnDevice(device, weights, self.registry)
        self.shared.upload_video_schedule(self.num_video_steps, self.snr_shift)
        self.shared.upload_action_schedule(self.num_action_steps, self.action_snr_shift)

        # On-device streaming 3D Wan2.2 VAE encoder (LVA_VAE_ENC) in the same sealed registry!
        wan_dir = resolve_frozen_wan_path(self.weights.wan_pretrained_path)
        vae_w = load_wan_vae3d_encoder_weights(wan_dir)
        self.vae_shared = LingBotVAVAEOnDevice(device, vae_w, self.registry)
        self.vae_prog = LingBotVAVAEEncProgram(device, self.vae_shared, grid_x=self.grid_x)
        self._vae_is_first: bool = True
        self._last_vae_dev_ms: float = 0.0

        # 4 modular persistent ttnn.generic_op DiT stages sharing the exact same 4.50 GB weight arena & KV cache!
        self.vid_loop_prog = WanDiTStageProgram(
            device, self.shared, self.preset, stage_name="LVA_VIDEO_LOOP", mt=8, b_cfg=2, action_mode=0, kv_commit=0
        )
        self.act_loop_prog = WanDiTStageProgram(
            device, self.shared, self.preset, stage_name="LVA_ACTION_LOOP", mt=1, b_cfg=1, action_mode=1, kv_commit=0
        )
        self.vid_com_prog = WanDiTStageProgram(
            device, self.shared, self.preset, stage_name="LVA_VIDEO_COMMIT", mt=8, b_cfg=2, action_mode=0, kv_commit=1
        )
        self.act_com_prog = WanDiTStageProgram(
            device, self.shared, self.preset, stage_name="LVA_ACTION_COMMIT", mt=2, b_cfg=2, action_mode=1, kv_commit=1
        )

        self.traces: Dict[str, Any] = {}
        self._frozen: Dict[str, Any] = {}
        self._prompt_kv_cache: Dict[str, Tuple[Any, Any, Any]] = {}  # instruction -> (h_k, h_v, h_mask)
        self._neg_kv_cpu: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self._resident_prompt: Optional[str] = None
        self._rope_cache: Dict[Tuple[int, bool], Tuple[Any, Any]] = {}
        self._act_mask_cache: Dict[bool, Any] = {}
        self._kv_mgr = _KVCacheManager()
        self._owns_device = False

        if load_frozen:
            self._ensure_frozen_modules()
        self.reset()
        if warmup:
            self.warmup()

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str = C.DEFAULT_DEMO_WEIGHTS_REPO,
        *,
        device=None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        **kwargs,
    ) -> "LingBotVAMegakernel":
        weights = load_lingbot_va_weights(repo_or_dir)
        own_dev = device is None
        if own_dev:
            device = open_megakernel_device(device_id, dispatch=dispatch)
        inst = cls(device, weights, dispatch=dispatch, **kwargs)
        inst._owns_device = own_dev
        return inst

    # ------------------------------------------------------------------ frozen UMT5-XXL text encoder (CPU, prompt-cached)
    def _ensure_frozen_modules(self) -> None:
        if self._frozen:
            return
        from transformers import T5TokenizerFast, UMT5EncoderModel

        wan_dir = resolve_frozen_wan_path(self.weights.wan_pretrained_path)
        te = (
            UMT5EncoderModel.from_pretrained(wan_dir, subfolder="text_encoder", torch_dtype=torch.bfloat16)
            .to("cpu")
            .eval()
        )
        tok = T5TokenizerFast.from_pretrained(wan_dir, subfolder="tokenizer")
        self._frozen = {
            "wan_dir": wan_dir,
            "text_encoder": te,
            "tokenizer": tok,
        }

    @torch.no_grad()
    def _encode_prompt_t5(self, text: str) -> Tuple[torch.Tensor, int]:
        import html
        import re

        self._ensure_frozen_modules()
        tok = self._frozen["tokenizer"]
        te = self._frozen["text_encoder"]
        cleaned = re.sub(r"\s+", " ", html.unescape(html.unescape(text)).strip()).strip()
        inputs = tok(
            [cleaned],
            padding="max_length",
            max_length=C.MAX_TXT_LEN,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        seq_len = int(inputs.attention_mask.gt(0).sum().item())
        emb = te(inputs.input_ids, inputs.attention_mask).last_hidden_state.to(torch.bfloat16)
        if seq_len < C.MAX_TXT_LEN:
            emb[:, seq_len:] = 0
        return emb, seq_len

    def _get_or_build_prompt_kv_host(self, instruction: str) -> Tuple[Any, Any, Any]:
        import ttnn

        cached = self._prompt_kv_cache.get(instruction)
        if cached is not None:
            return cached
        if self._neg_kv_cpu is None:
            neg_emb, neg_len = self._encode_prompt_t5("")
            self._neg_kv_cpu = self.weights.precompute_text_kv(neg_emb, neg_len)
        pos_emb, pos_len = self._encode_prompt_t5(instruction)
        k_pos, v_pos, m_pos = self.weights.precompute_text_kv(pos_emb, pos_len)
        k_neg, v_neg, m_neg = self._neg_kv_cpu

        # Layout: [30, 2 (pos,neg), 24, 64, 128] -> [-1, 128]
        k_both = torch.stack([k_pos, k_neg], dim=1).reshape(-1, C.HEAD_DIM).contiguous()
        v_both = torch.stack([v_pos, v_neg], dim=1).reshape(-1, C.HEAD_DIM).contiguous()
        m_both = torch.cat([m_pos, m_neg], dim=0).contiguous()  # [64, 64]

        entry = (
            ttnn.from_torch(k_both, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            ttnn.from_torch(v_both, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            ttnn.from_torch(m_both, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
        )
        self._prompt_kv_cache[instruction] = entry
        return entry

    def ensure_prompt_on_device(self, instruction: str) -> None:
        import ttnn

        if self._resident_prompt == instruction:
            return
        hk, hv, hm = self._get_or_build_prompt_kv_host(instruction)
        ttnn.copy_host_to_device_tensor(hk, self.shared.k_txt)
        ttnn.copy_host_to_device_tensor(hv, self.shared.v_txt)
        ttnn.copy_host_to_device_tensor(hm, self.shared.txt_mask)
        self._resident_prompt = instruction

    @torch.no_grad()
    def encode_frames_vae(self, raw_frames: List[Tuple[np.ndarray, np.ndarray]]) -> torch.Tensor:
        """Encode ``F`` observed ``(agentview_rgb, wrist_rgb)`` pairs on-device via ``LVA_VAE_ENC``!

        Returns normalized video latent ``[1, 48, F_lat, 8, 16]`` fp32.
        """
        import ttnn

        n_f = len(raw_frames)
        is_first = self._vae_is_first
        t_lat = 1 if is_first else (n_f // 4)
        pix_cpu = preprocess_and_pack_vae_input(raw_frames, image_hflip=self.weights.image_hflip)
        pix_h = ttnn.from_torch(pix_cpu, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ctrl_cpu = torch.zeros(1, VAE_CTRL_WORDS, dtype=torch.int32)
        ctrl_cpu[0, 0] = n_f
        ctrl_cpu[0, 1] = 1 if is_first else 0
        ctrl_h = ttnn.from_torch(ctrl_cpu, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(pix_h, self.vae_shared.pix)
        ttnn.copy_host_to_device_tensor(ctrl_h, self.vae_shared.ctrl)

        if "vae_enc" in self.traces:
            self._last_vae_dev_ms = self._replay_trace("vae_enc")
        else:
            t0 = time.perf_counter()
            self.vae_prog.run()
            ttnn.synchronize_device(self.device)
            self._last_vae_dev_ms = (time.perf_counter() - t0) * 1e3

        raw_out = ttnn.to_torch(self.vae_shared.bout)
        self._vae_is_first = False
        return unpack_vae_output(raw_out, t_lat)

    # ------------------------------------------------------------------ cached host RoPE & masks
    def _get_rope_host(self, frame_st_id: int, *, action_mode: bool) -> Tuple[Any, Any]:
        import ttnn

        key = (int(frame_st_id), bool(action_mode))
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        cos_t, sin_t = C.build_wan_rope_cos_sin_eo(frame_st_id, action_mode=action_mode)
        entry = (
            ttnn.from_torch(cos_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            ttnn.from_torch(sin_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
        )
        self._rope_cache[key] = entry
        return entry

    def _get_act_mask_host(self, is_first: bool) -> Any:
        import ttnn

        cached = self._act_mask_cache.get(bool(is_first))
        if cached is not None:
            return cached
        m = torch.zeros(TILE, C.ACTION_DIM_PAD, dtype=torch.bfloat16)
        r0 = C.ACTION_PER_FRAME if is_first else 0  # zero frame 0 (rows 0..3) on first chunk!
        for ch in self.weights.used_action_channel_ids:
            m[r0 : C.ACT_TOKENS_PER_CHUNK, ch] = 1.0
        ht = ttnn.from_torch(m.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        self._act_mask_cache[bool(is_first)] = ht
        return ht

    # ------------------------------------------------------------------ Warmup, Seal, & Trace Capture
    def warmup(self) -> float:
        """Eager-compile all 4 stages, seal persistent buffer registry, and capture 4 Metal traces."""
        import ttnn

        t0 = time.perf_counter()
        sh = self.shared
        put = ttnn.copy_host_to_device_tensor

        # Populate safe finite warmup inputs (zeros / valid masks -> zero NaNs!)
        h_tmask = ttnn.from_torch(
            torch.zeros(2 * TILE, C.TXT_KV_SLOTS, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
        )
        put(h_tmask, sh.txt_mask)
        put(
            ttnn.from_torch(torch.zeros(C.VID_TOKENS_PER_CHUNK, C.PATCH_DIM), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT),
            sh.noise_vid,
        )
        put(ttnn.from_torch(torch.zeros(TILE, C.ACTION_DIM_PAD), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), sh.noise_act)
        cv, sv = self._get_rope_host(0, action_mode=False)
        ca, sa = self._get_rope_host(0, action_mode=True)
        put(cv, sh.cos_vid)
        put(sv, sh.sin_vid)
        put(ca, sh.cos_act)
        put(sa, sh.sin_act)
        put(self._get_act_mask_host(True), sh.act_mask)

        # 1-step dummy CTRL blocks for fast eager compilation & trace capture!
        put(
            build_ctrl_tensor(
                num_steps=1,
                do_pred_kv=False,
                is_first=True,
                active_kv=4,
                write_slot=0,
                guidance_scale=self.guidance_scale,
                deltas=torch.tensor([-1.0]),
            ),
            sh.ctrl_vid,
        )
        put(
            build_ctrl_tensor(
                num_steps=1,
                do_pred_kv=False,
                is_first=True,
                active_kv=5,
                write_slot=4,
                guidance_scale=1.0,
                deltas=torch.tensor([-1.0]),
            ),
            sh.ctrl_act,
        )
        put(build_ctrl_tensor(num_steps=1, active_kv=4, write_slot=0), sh.ctrl_vcom)
        put(build_ctrl_tensor(num_steps=1, active_kv=5, write_slot=4), sh.ctrl_acom)
        # Safe finite warmup inputs for LVA_VAE_ENC (F=1, is_first=1)
        put(
            ttnn.from_torch(
                torch.zeros(2 * 16 * 64 * 2 * TILE, TILE, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            ),
            self.vae_shared.pix,
        )
        vae_ctrl = torch.zeros(1, VAE_CTRL_WORDS, dtype=torch.int32)
        vae_ctrl[0, 0] = 1
        vae_ctrl[0, 1] = 1
        put(ttnn.from_torch(vae_ctrl, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), self.vae_shared.ctrl)
        ttnn.synchronize_device(self.device)

        stages = [
            ("vae_enc", self.vae_prog),
            ("vid_loop", self.vid_loop_prog),
            ("act_loop", self.act_loop_prog),
            ("vid_commit", self.vid_com_prog),
            ("act_commit", self.act_com_prog),
        ]

        # 1. Eager compile ALL 5 stages FIRST (before sealing!)
        for name, prog in stages:
            if name not in self.traces:
                prog.run()
        ttnn.synchronize_device(self.device)

        # 2. Seal persistent buffer addresses!
        self.registry.seal()

        # 3. Capture ONE Metal trace per stage (replayed forever across ALL chunks & runtime step schedules!)
        for name, prog in stages:
            if name in self.traces:
                continue
            self.device.set_program_cache_misses_allowed(False)
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            try:
                prog.run()
            finally:
                ttnn.end_trace_capture(self.device, tid, cq_id=0)
                self.device.set_program_cache_misses_allowed(True)
            self.traces[name] = tid
        ttnn.synchronize_device(self.device)
        self._vae_is_first = True
        return time.perf_counter() - t0

    def reconfigure_runtime(
        self,
        *,
        num_video_steps: Optional[int] = None,
        num_action_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        snr_shift: Optional[float] = None,
        action_snr_shift: Optional[float] = None,
    ) -> None:
        """Update runtime denoising steps, CFG scale, or SNR shifts with ZERO recompile & ZERO trace recapture!"""
        if num_video_steps is not None:
            self.num_video_steps = int(num_video_steps)
        if num_action_steps is not None:
            self.num_action_steps = int(num_action_steps)
        if guidance_scale is not None:
            self.guidance_scale = float(guidance_scale)
        if snr_shift is not None:
            self.snr_shift = float(snr_shift)
        if action_snr_shift is not None:
            self.action_snr_shift = float(action_snr_shift)
        self.shared.upload_video_schedule(self.num_video_steps, self.snr_shift)
        self.shared.upload_action_schedule(self.num_action_steps, self.action_snr_shift)

    # ------------------------------------------------------------------ Episode Streaming State
    def reset(self) -> None:
        """Reset all per-episode streaming state (KV cache, queues, frame counter, causal VAE cache)."""
        self._action_queue: deque = deque()
        self._obs_buffer: List[Tuple[np.ndarray, np.ndarray]] = []
        self._executed_actions: Optional[torch.Tensor] = None
        self._init_latent: Optional[torch.Tensor] = None
        self._started: bool = False
        self._first_chunk: bool = True
        self._frame_st_id: int = 0
        self._prompt: Optional[str] = None
        self._kv_mgr.reset()
        self._vae_is_first = True
        self._last_vae_dev_ms = 0.0

    # ------------------------------------------------------------------ Low-Level Stage Replay Helpers
    def _replay_trace(self, name: str) -> float:
        import ttnn

        self.registry.verify()
        t0 = time.perf_counter()
        ttnn.execute_trace(self.device, self.traces[name], cq_id=0, blocking=False)
        ttnn.synchronize_device(self.device)
        return (time.perf_counter() - t0) * 1e3

    def _commit_kv_chunk(self, vid_latents: torch.Tensor, act_full_norm: torch.Tensor, frame_st_id: int) -> float:
        import ttnn

        put = ttnn.copy_host_to_device_tensor
        sh = self.shared

        # 1. Video KV commit (B=2 CFG, update_cache=2)
        v_slot, v_active, v_codes = self._kv_mgr.plan_video_commit()
        v_seq = C.patchify_video_latents(vid_latents)  # [128, 192] fp32
        cv, sv = self._get_rope_host(frame_st_id, action_mode=False)
        put(ttnn.from_torch(v_seq, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), sh.noise_vid)
        put(cv, sh.cos_vid)
        put(sv, sh.sin_vid)
        put(build_ctrl_tensor(num_steps=1, active_kv=v_active, write_slot=v_slot, kv_codes=v_codes), sh.ctrl_vcom)
        t_v = self._replay_trace("vid_commit")

        # 2. Action KV commit (B=2 CFG, update_cache=2)
        a_slot, a_active, a_codes = self._kv_mgr.plan_action_commit()
        a_seq = torch.zeros(TILE, C.ACTION_DIM_PAD, dtype=torch.float32)
        # act_full_norm: [1, 30, 4, 4, 1] -> [16, 30]
        a_flat = act_full_norm[0, :, :, :, 0].permute(1, 2, 0).reshape(C.ACT_TOKENS_PER_CHUNK, C.ACTION_DIM).float()
        a_seq[: C.ACT_TOKENS_PER_CHUNK, : C.ACTION_DIM] = a_flat
        ca, sa = self._get_rope_host(frame_st_id, action_mode=True)
        put(ttnn.from_torch(a_seq, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), sh.noise_act)
        put(ca, sh.cos_act)
        put(sa, sh.sin_act)
        put(build_ctrl_tensor(num_steps=1, active_kv=a_active, write_slot=a_slot, kv_codes=a_codes), sh.ctrl_acom)
        t_a = self._replay_trace("act_commit")
        return t_v + t_a

    def _denoise_chunk(
        self,
        *,
        init_latent: Optional[torch.Tensor],
        frame_st_id: int,
        seed: Optional[int] = None,
        video_noise: Optional[torch.Tensor] = None,
        action_noise: Optional[torch.Tensor] = None,
        return_video: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], float, float]:
        """Run ``LVA_VIDEO_LOOP`` (with pred-KV pass) + ``LVA_ACTION_LOOP`` via Metal trace replay."""
        import ttnn

        put = ttnn.copy_host_to_device_tensor
        sh = self.shared
        is_first = (frame_st_id == 0) and (init_latent is not None)

        gen = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        if video_noise is None:
            v_lat = torch.randn(1, C.IN_CHANNELS, C.FRAME_CHUNK_SIZE, C.LATENT_H, C.LATENT_W, generator=gen, dtype=torch.bfloat16).float()
        else:
            v_lat = video_noise.float().clone()
        if is_first and init_latent is not None:
            v_lat[:, :, 0:1] = init_latent[:, :, 0:1].float()

        if action_noise is None:
            a_lat = torch.randn(1, C.ACTION_DIM, C.FRAME_CHUNK_SIZE, C.ACTION_PER_FRAME, 1, generator=gen, dtype=torch.bfloat16).float()
        else:
            a_lat = action_noise.float().clone()
        if is_first:
            a_lat[:, :, 0:1] = 0.0
        unused = [i for i in range(C.ACTION_DIM) if i not in self.weights.used_action_channel_ids]
        a_lat[:, unused] = 0.0

        # 1. Stage 1: LVA_VIDEO_LOOP (num_video_steps CFG denoising + clean t=0 pred-KV pass!)
        v_slot, v_active, v_codes = self._kv_mgr.plan_video_denoise()
        v_seq = C.patchify_video_latents(v_lat)
        cv, sv = self._get_rope_host(frame_st_id, action_mode=False)
        put(ttnn.from_torch(v_seq, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), sh.noise_vid)
        put(cv, sh.cos_vid)
        put(sv, sh.sin_vid)
        put(
            build_ctrl_tensor(
                num_steps=self.num_video_steps,
                do_pred_kv=True,
                is_first=is_first,
                active_kv=v_active,
                write_slot=v_slot,
                pred_active_kv=v_active,
                pred_write_slot=v_slot,
                guidance_scale=self.guidance_scale,
                deltas=sh.vid_deltas,
                kv_codes=v_codes,
                pred_kv_codes=v_codes,
            ),
            sh.ctrl_vid,
        )
        vid_ms = self._replay_trace("vid_loop")
        if return_video:
            v_out_seq = ttnn.to_torch(sh.out_vid).float()[: C.VID_TOKENS_PER_CHUNK, : C.PATCH_DIM].clone()
            v_out: Optional[torch.Tensor] = C.unpatchify_video_latents(v_out_seq)
        else:
            v_out = None

        # 2. Stage 2: LVA_ACTION_LOOP (num_action_steps denoising!)
        a_slot, a_active, a_codes = self._kv_mgr.plan_action_denoise()
        a_seq = torch.zeros(TILE, C.ACTION_DIM_PAD, dtype=torch.float32)
        a_seq[: C.ACT_TOKENS_PER_CHUNK, : C.ACTION_DIM] = (
            a_lat[0, :, :, :, 0].permute(1, 2, 0).reshape(C.ACT_TOKENS_PER_CHUNK, C.ACTION_DIM)
        )
        ca, sa = self._get_rope_host(frame_st_id, action_mode=True)
        put(ttnn.from_torch(a_seq, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), sh.noise_act)
        put(ca, sh.cos_act)
        put(sa, sh.sin_act)
        put(self._get_act_mask_host(is_first), sh.act_mask)
        put(
            build_ctrl_tensor(
                num_steps=self.num_action_steps,
                do_pred_kv=False,
                is_first=is_first,
                active_kv=a_active,
                write_slot=a_slot,
                guidance_scale=1.0,
                deltas=sh.act_deltas,
                kv_codes=a_codes,
            ),
            sh.ctrl_act,
        )
        act_ms = self._replay_trace("act_loop")
        a_out_seq = ttnn.to_torch(sh.out_act).float()[: C.ACT_TOKENS_PER_CHUNK, : C.ACTION_DIM].clone()
        a_out = (
            a_out_seq.reshape(C.FRAME_CHUNK_SIZE, C.ACTION_PER_FRAME, C.ACTION_DIM)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .unsqueeze(-1)
            .contiguous()
        )  # [1, 30, 4, 4, 1]
        return a_out, v_out, vid_ms, act_ms

    # ------------------------------------------------------------------ High-Level Policy API
    def predict_chunk(
        self,
        *,
        images: Optional[Sequence[np.ndarray]] = None,
        instruction: Optional[str] = None,
        seed: Optional[int] = None,
        video_noise: Optional[torch.Tensor] = None,
        action_noise: Optional[torch.Tensor] = None,
        return_video: bool = True,
    ) -> LingBotVAChunkPrediction:
        """Run one autoregressive LingBot-VA chunk (on-device VAE + streaming KV commit + video/action denoising)."""
        t0 = time.perf_counter()
        if instruction is not None and self._prompt is None:
            self._prompt = instruction
        assert self._prompt is not None, "Instruction must be provided on first chunk!"
        self.ensure_prompt_on_device(self._prompt)

        is_first = self._first_chunk
        vae_ms = 0.0
        vae_dev_ms = 0.0
        kv_commit_ms = 0.0

        if is_first:
            assert images is not None and len(images) == 2
            tv0 = time.perf_counter()
            init_latent = self.encode_frames_vae([(images[0], images[1])])
            vae_ms = (time.perf_counter() - tv0) * 1e3
            vae_dev_ms = self._last_vae_dev_ms
            self._init_latent = init_latent
            self._obs_buffer = []
            actions_full, v_latents, vid_ms, act_ms = self._denoise_chunk(
                init_latent=init_latent,
                frame_st_id=0,
                seed=seed,
                video_noise=video_noise,
                action_noise=action_noise,
                return_video=return_video,
            )
            self._first_chunk = False
            cur_st_id = 0
        else:
            # Feed real observed keyframes + previous chunk's executed actions into KV cache!
            if self._obs_buffer and self._executed_actions is not None:
                tv0 = time.perf_counter()
                real_lat = self.encode_frames_vae(self._obs_buffer)
                vae_ms = (time.perf_counter() - tv0) * 1e3
                vae_dev_ms = self._last_vae_dev_ms
                if self._frame_st_id == 0 and self._init_latent is not None:
                    real_lat = torch.cat([self._init_latent, real_lat], dim=2)
                kv_commit_ms = self._commit_kv_chunk(real_lat, self._executed_actions, self._frame_st_id)
                self._frame_st_id += int(real_lat.shape[2])
                self._obs_buffer = []
            cur_st_id = self._frame_st_id
            actions_full, v_latents, vid_ms, act_ms = self._denoise_chunk(
                init_latent=None,
                frame_st_id=cur_st_id,
                seed=seed,
                video_noise=video_noise,
                action_noise=action_noise,
                return_video=return_video,
            )

        self._executed_actions = actions_full

        # Extract used channels [0..6]; drop frame 0 on first chunk (exact match to modeling_lingbot_va.py!)
        used = list(self.weights.used_action_channel_ids)
        a = actions_full[:, used]  # [1, 7, 4, 4, 1]
        if is_first:
            a = a[:, :, 1:]  # [1, 7, 3, 4, 1] -> 12 actions
        a_norm = a.squeeze(-1).flatten(2).transpose(1, 2).squeeze(0).contiguous().float()  # [12 or 16, 7]
        a_phys = C.unnormalize_actions_quantiles(a_norm, self.weights.action_q01, self.weights.action_q99)

        dev_ms = vae_dev_ms + kv_commit_ms + vid_ms + act_ms
        return LingBotVAChunkPrediction(
            actions=a_phys.astype(np.float32),
            actions_norm=a_norm.numpy().astype(np.float32),
            actions_full_norm=actions_full,
            video_latents=v_latents if v_latents is not None else torch.empty(0),
            is_first_chunk=is_first,
            frame_st_id=cur_st_id,
            num_video_steps=self.num_video_steps,
            num_action_steps=self.num_action_steps,
            device_ms=dev_ms,
            kv_commit_ms=kv_commit_ms,
            video_ms=vid_ms,
            action_ms=act_ms,
            vae_ms=vae_ms,
            total_ms=(time.perf_counter() - t0) * 1e3,
        )

    def select_action(
        self,
        images: Sequence[np.ndarray],
        instruction: str,
        *,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, Optional[LingBotVAChunkPrediction]]:
        """Exact closed-loop streaming ``select_action`` matching ``LingBotVAPolicy.select_action``!

        Returns ``(action [7] float32, chunk_pred_or_None)``. ``chunk_pred`` is non-None ONLY on
        chunk-refill steps (every 12 steps on chunk 0, then every 16 steps thereafter).
        """
        chunk_pred: Optional[LingBotVAChunkPrediction] = None
        if not self._started:
            self._started = True
            chunk_pred = self.predict_chunk(images=images, instruction=instruction, seed=seed, return_video=False)
            for k in range(chunk_pred.actions.shape[0]):
                self._action_queue.append(chunk_pred.actions[k])
            self._obs_buffer = []
        else:
            # Every post-action observation is a keyframe (keyframe_stride = max(1, 4 // 4) = 1)
            self._obs_buffer.append((images[0], images[1]))
            if len(self._action_queue) == 0:
                chunk_pred = self.predict_chunk(images=None, instruction=instruction, seed=seed, return_video=False)
                for k in range(chunk_pred.actions.shape[0]):
                    self._action_queue.append(chunk_pred.actions[k])
        return self._action_queue.popleft(), chunk_pred

    # ------------------------------------------------------------------ Benchmarking & Lifecycle
    def benchmark_replay(
        self,
        *,
        num_video_steps: int,
        num_action_steps: int,
        active_kv: int = 14,
        include_kv_commit: bool = False,
        n_warmup: int = 3,
        n_iters: int = 10,
    ) -> Tuple[float, float, float]:
        """Measure steady-state pure Blackhole Metal trace replay (median, p10, p90) in ms for one chunk."""
        import ttnn

        self.reconfigure_runtime(num_video_steps=num_video_steps, num_action_steps=num_action_steps)
        sh = self.shared
        put = ttnn.copy_host_to_device_tensor

        v_active = max(4, min(int(active_kv), C.MAX_KV_TILES - 1))
        a_active = min(v_active + 1, C.MAX_KV_TILES)
        put(
            build_ctrl_tensor(
                num_steps=num_video_steps,
                do_pred_kv=True,
                is_first=False,
                active_kv=v_active,
                write_slot=v_active - 4,
                pred_active_kv=v_active,
                pred_write_slot=v_active - 4,
                guidance_scale=self.guidance_scale,
                deltas=sh.vid_deltas,
            ),
            sh.ctrl_vid,
        )
        put(
            build_ctrl_tensor(
                num_steps=num_action_steps,
                do_pred_kv=False,
                is_first=False,
                active_kv=a_active,
                write_slot=a_active - 1,
                guidance_scale=1.0,
                deltas=sh.act_deltas,
            ),
            sh.ctrl_act,
        )
        if include_kv_commit:
            put(build_ctrl_tensor(num_steps=1, active_kv=v_active, write_slot=0), sh.ctrl_vcom)
            put(build_ctrl_tensor(num_steps=1, active_kv=a_active, write_slot=4), sh.ctrl_acom)
        ttnn.synchronize_device(self.device)

        def run_once() -> float:
            self.registry.verify()
            t0 = time.perf_counter()
            if include_kv_commit:
                ttnn.execute_trace(self.device, self.traces["vid_commit"], cq_id=0, blocking=False)
                ttnn.execute_trace(self.device, self.traces["act_commit"], cq_id=0, blocking=False)
            ttnn.execute_trace(self.device, self.traces["vid_loop"], cq_id=0, blocking=False)
            ttnn.execute_trace(self.device, self.traces["act_loop"], cq_id=0, blocking=False)
            ttnn.synchronize_device(self.device)
            return (time.perf_counter() - t0) * 1e3

        for _ in range(n_warmup):
            run_once()
        lats = [run_once() for _ in range(n_iters)]
        arr = np.asarray(lats, dtype=np.float64)
        return (
            round(float(np.median(arr)), 2),
            round(float(np.percentile(arr, 10)), 2),
            round(float(np.percentile(arr, 90)), 2),
        )

    def info(self) -> Dict[str, Any]:
        return {
            "model": "lingbot-va-base-p150",
            "weights_repo": self.weights.repo_id,
            "dispatch": self.dispatch_mode,
            "profile": self.profile_name,
            "grid": f"{self.grid_x}x{self.grid_y}",
            "num_layers": C.NUM_LAYERS,
            "hidden_dim": C.HIDDEN_DIM,
            "ffn_dim": C.FFN_DIM,
            "num_heads": C.NUM_HEADS,
            "head_dim": C.HEAD_DIM,
            "frame_chunk_size": C.FRAME_CHUNK_SIZE,
            "action_per_frame": C.ACTION_PER_FRAME,
            "max_kv_tiles": C.MAX_KV_TILES,
            "txt_kv_slots": C.TXT_KV_SLOTS,
            "num_video_steps": self.num_video_steps,
            "num_action_steps": self.num_action_steps,
            "guidance_scale": self.guidance_scale,
            "snr_shift": self.snr_shift,
            "action_snr_shift": self.action_snr_shift,
            "mm_fidelity": self.mm_fidelity,
            "att_fidelity": self.att_fidelity,
            "kernel_digest": self.kernel_digest,
            "stages": ["LVA_VAE_ENC", "LVA_VIDEO_LOOP", "LVA_ACTION_LOOP", "LVA_VIDEO_COMMIT", "LVA_ACTION_COMMIT"],
        }

    def release_traces(self) -> None:
        import ttnn

        for tid in self.traces.values():
            try:
                ttnn.release_trace(self.device, tid)
            except Exception:
                pass
        self.traces.clear()

    def close(self) -> None:
        import ttnn

        self.release_traces()
        self.registry.deallocate_all()
        if self._owns_device and self.device is not None:
            ttnn.close_device(self.device)
            self.device = None
