"""``LingBotVATPMegakernel``: Multi-Chip Tensor-Parallel (``TP=2`` ``1x2`` & ``TP=4`` ``1x4``) Persistent Blackhole Host.

Five modular persistent ``ttnn.generic_op`` mesh stages captured in sealed Metal traces:
  0. ``LVA_TP_VAE_ENC``       : Cam-Parallel streaming 3D Wan2.2 VAE Encoder (Chip 0=Cam 0 || Chip 1=Cam 1 -> ~18 ms!)
  1. ``LVA_TP_VIDEO_LOOP``    : TP-sharded 30L Wan2.2-5B Video CFG denoising + pred-KV pass (in-kernel Fabric AllReduce!)
  2. ``LVA_TP_ACTION_LOOP``   : TP-sharded 30L Action denoising (8-way Split-K SDPA + fp32 in-kernel Fabric AllReduce!)
  3. ``LVA_TP_VIDEO_COMMIT``  : 1-pass real keyframe Video KV-cache commit (B=2 CFG)
  4. ``LVA_TP_ACTION_COMMIT`` : 1-pass executed Action KV-cache commit (B=2 CFG)
"""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tt_lerobot.megakernel.common import TILE, resolve_dispatch_profile
from tt_lerobot.megakernel.fabric_tp.mesh import (
    MeshPersistentBufferRegistry,
    close_tp_mesh,
    discover_mesh_dram_halves,
    open_tp_mesh,
    pinned_threads,
    relax_dispatch_affinity,
)
from tt_lerobot.megakernel.lingbot_va import config as C
from tt_lerobot.megakernel.lingbot_va.dit_program import build_ctrl_tensor
from tt_lerobot.megakernel.lingbot_va.model import _KVCacheManager
from tt_lerobot.megakernel.lingbot_va.vae_program import (
    CTRL_WORDS as VAE_CTRL_WORDS,
    load_wan_vae3d_encoder_weights,
)
from tt_lerobot.megakernel.lingbot_va.weights import (
    LingBotVAFoldedWeights,
    load_lingbot_va_weights,
    resolve_frozen_wan_path,
)
from .config import LingBotVATPCompiledPreset, lingbot_va_tp_kernel_digest, make_tp_preset
from .dit_program import WanDiTTPStageProgram, WanDiTTPWeightsOnDevice
from .vae_program import (
    LingBotVATPVAEEncProgram,
    LingBotVATPVAEOnDevice,
    preprocess_and_pack_vae_input_per_cam,
    unpack_vae_output_per_cam,
)
from .weights import shard_text_kv_for_tp


@dataclass
class LingBotVATPChunkPrediction:
    actions: np.ndarray
    actions_norm: np.ndarray
    actions_full_norm: torch.Tensor
    video_latents: torch.Tensor
    is_first_chunk: bool
    frame_st_id: int
    num_video_steps: int
    num_action_steps: int
    tp_size: int
    device_ms: float
    kv_commit_ms: float
    video_ms: float
    action_ms: float
    vae_ms: float
    total_ms: float


class LingBotVATPMegakernel:
    """Multi-chip Tensor-Parallel (``TP in (2, 4)``) persistent Blackhole megakernel policy for LingBot-VA."""

    def __init__(
        self,
        mesh: Any,
        weights: LingBotVAFoldedWeights,
        *,
        tp_size: Optional[int] = None,
        parallel_mode: str = "auto",
        num_video_steps: int = C.DEFAULT_VIDEO_STEPS,
        num_action_steps: int = C.DEFAULT_ACTION_STEPS,
        guidance_scale: float = C.DEFAULT_GUIDANCE_SCALE,
        snr_shift: float = C.DEFAULT_SNR_SHIFT,
        action_snr_shift: float = C.DEFAULT_ACTION_SNR_SHIFT,
        mm_fidelity: Optional[int] = None,
        att_fidelity: Optional[int] = None,
        ar_fp32_action: bool = False,
        ar_fp32_video: bool = False,
        dispatch: Optional[str] = None,
        load_frozen: bool = True,
        relax_affinity: bool = True,
        keep_threads: Sequence[int] = (),
        warmup: bool = True,
    ) -> None:
        self.mesh = mesh
        self.device = mesh
        self.weights = weights

        mesh_shape = tuple(mesh.shape)
        inferred_tp = int(mesh_shape[1]) if len(mesh_shape) == 2 and mesh_shape[0] == 1 else int(mesh.get_num_devices())
        self.tp_size = int(tp_size if tp_size is not None else inferred_tp)
        if self.tp_size not in (2, 4) or mesh_shape != (1, self.tp_size):
            raise ValueError(f"Expected 1 x {self.tp_size} mesh for TP in (2, 4), got shape={mesh_shape}")

        self.profile_name, self.dispatch_mode, self.grid_x = resolve_dispatch_profile(dispatch)
        self.grid_y = 10

        env_mf = os.environ.get("LVA_MM_FID")
        env_af = os.environ.get("LVA_ATT_FID")
        self.mm_fidelity = int(mm_fidelity if mm_fidelity is not None else (env_mf if env_mf else 0))
        self.att_fidelity = int(att_fidelity if att_fidelity is not None else (env_af if env_af else 0))

        self.preset: LingBotVATPCompiledPreset = make_tp_preset(
            tp_size=self.tp_size,
            parallel_mode=parallel_mode,
            grid_x=self.grid_x,
            grid_y=self.grid_y,
            num_cameras=C.NUM_CAMERAS,
            mm_fidelity=self.mm_fidelity,
            att_fidelity=self.att_fidelity,
            cam_parallel_vae=True,
            ar_fp32_action=ar_fp32_action,
            ar_fp32_video=ar_fp32_video,
        )
        self.kernel_digest = lingbot_va_tp_kernel_digest()
        self.halves = discover_mesh_dram_halves(mesh, ncol=self.grid_x)

        self.num_video_steps = int(num_video_steps)
        self.num_action_steps = int(num_action_steps)
        self.guidance_scale = float(guidance_scale)
        self.snr_shift = float(snr_shift)
        self.action_snr_shift = float(action_snr_shift)

        # Allocate EVERY persistent mesh buffer across ALL 5 stages BEFORE trace capture!
        self.registry = MeshPersistentBufferRegistry()
        self.shared = WanDiTTPWeightsOnDevice(
            mesh, weights, self.registry, tp_size=self.tp_size, ncol=self.grid_x, halves=self.halves
        )
        self.shared.upload_video_schedule(self.num_video_steps, self.snr_shift)
        self.shared.upload_action_schedule(self.num_action_steps, self.action_snr_shift)

        # Cam-Parallel streaming 3D Wan2.2 VAE encoder (Chip 0 = Cam 0 || Chip 1 = Cam 1)
        wan_dir = resolve_frozen_wan_path(self.weights.wan_pretrained_path)
        vae_w = load_wan_vae3d_encoder_weights(wan_dir)
        self.vae_shared = LingBotVATPVAEOnDevice(mesh, vae_w, self.registry, tp_size=self.tp_size)
        self.vae_prog = LingBotVATPVAEEncProgram(mesh, self.vae_shared, grid_x=self.grid_x)
        self._vae_is_first: bool = True
        self._last_vae_dev_ms: float = 0.0

        # 4 modular TP-sharded DiT stages sharing ONE sharded weight arena & KV cache!
        self.vid_loop_prog = WanDiTTPStageProgram(
            mesh, self.shared, self.preset,
            stage_name="LVA_TP_VIDEO_LOOP", mt=8, b_cfg=2, action_mode=0, kv_commit=0,
            ar_fp32=self.preset.ar_fp32_video,
        )
        self.act_loop_prog = WanDiTTPStageProgram(
            mesh, self.shared, self.preset,
            stage_name="LVA_TP_ACTION_LOOP", mt=1, b_cfg=1, action_mode=1, kv_commit=0,
            ar_fp32=self.preset.ar_fp32_action,
        )
        self.vid_com_prog = WanDiTTPStageProgram(
            mesh, self.shared, self.preset,
            stage_name="LVA_TP_VIDEO_COMMIT", mt=8, b_cfg=2, action_mode=0, kv_commit=1,
            ar_fp32=self.preset.ar_fp32_video,
        )
        self.act_com_prog = WanDiTTPStageProgram(
            mesh, self.shared, self.preset,
            stage_name="LVA_TP_ACTION_COMMIT", mt=2, b_cfg=2, action_mode=1, kv_commit=1,
            ar_fp32=False,
        )

        self.traces: Dict[str, Any] = {}
        self._frozen: Dict[str, Any] = {}
        self._prompt_kv_cache: Dict[str, Tuple[List[Any], List[Any], Any]] = {}
        self._neg_kv_cpu: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self._resident_prompt: Optional[str] = None
        self._rope_cache: Dict[Tuple[int, bool], Tuple[Any, Any]] = {}
        self._act_mask_cache: Dict[bool, Any] = {}
        self._kv_mgr = _KVCacheManager()
        self._owns_mesh = False
        self._prev_fabric = None
        self._relax_affinity = bool(relax_affinity)
        self._keep_threads = frozenset(keep_threads)
        if self._relax_affinity:
            relax_dispatch_affinity(self._keep_threads)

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
        tp_size: int = 2,
        mesh: Any = None,
        dispatch: Optional[str] = None,
        **kwargs,
    ) -> "LingBotVATPMegakernel":
        weights = load_lingbot_va_weights(repo_or_dir)
        own_mesh = mesh is None
        keep = pinned_threads()
        prev_fabric = None
        if own_mesh:
            mesh, prev_fabric = open_tp_mesh(tp_size, dispatch=dispatch)
        try:
            inst = cls(mesh, weights, tp_size=tp_size, dispatch=dispatch, keep_threads=keep, **kwargs)
        except BaseException:
            if own_mesh:
                close_tp_mesh(mesh, prev_fabric)
            raise
        inst._owns_mesh = own_mesh
        inst._prev_fabric = prev_fabric
        return inst

    # ------------------------------------------------------------------ Frozen UMT5-XXL Text Encoder (Host, Cached)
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
        self._frozen = {"wan_dir": wan_dir, "text_encoder": te, "tokenizer": tok}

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

        k_shards, v_shards = shard_text_kv_for_tp(k_pos, v_pos, k_neg, v_neg, self.tp_size)
        m_both = torch.cat([m_pos, m_neg], dim=0).contiguous()

        hk = ttnn.from_torch(
            torch.cat([kc.squeeze(0) for kc in k_shards], dim=0).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
        )
        hv = ttnn.from_torch(
            torch.cat([vc.squeeze(0) for vc in v_shards], dim=0).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
        )
        hm = ttnn.from_torch(m_both, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        entry = (hk, hv, hm)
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

    # ------------------------------------------------------------------ Cam-Parallel On-Device 3D VAE Encoder
    @torch.no_grad()
    def encode_frames_vae(self, raw_frames: List[Tuple[np.ndarray, np.ndarray]]) -> torch.Tensor:
        """Encode ``F`` observed ``(agentview_rgb, wrist_rgb)`` pairs in parallel (Cam 0 on Chip 0 || Cam 1 on Chip 1)!"""
        import ttnn

        n_f = len(raw_frames)
        is_first = self._vae_is_first
        t_lat = 1 if is_first else (n_f // 4)
        cam0_cpu, cam1_cpu = preprocess_and_pack_vae_input_per_cam(
            raw_frames, image_hflip=self.weights.image_hflip
        )
        cam_list = [cam0_cpu, cam1_cpu] if self.tp_size == 2 else [cam0_cpu, cam1_cpu, cam0_cpu, cam1_cpu]
        h_pix = ttnn.from_torch(
            torch.cat(cam_list, dim=0).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
        )
        ttnn.copy_host_to_device_tensor(h_pix, self.vae_shared.pix)
        ctrl_cpu = torch.zeros(1, VAE_CTRL_WORDS, dtype=torch.int32)
        ctrl_cpu[0, 0] = n_f
        ctrl_cpu[0, 1] = 1 if is_first else 0
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(ctrl_cpu, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), self.vae_shared.ctrl
        )

        if "vae_enc" in self.traces:
            self._last_vae_dev_ms = self._replay_trace("vae_enc")
        else:
            t0 = time.perf_counter()
            self.vae_prog.run()
            ttnn.synchronize_device(self.mesh)
            self._last_vae_dev_ms = (time.perf_counter() - t0) * 1e3

        bout_devs = ttnn.get_device_tensors(self.vae_shared.bout)
        raw0 = ttnn.to_torch(bout_devs[0])
        raw1 = ttnn.to_torch(bout_devs[1])
        self._vae_is_first = False
        return unpack_vae_output_per_cam(raw0, raw1, t_lat)

    # ------------------------------------------------------------------ Cached Host RoPE & Masks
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
        r0 = C.ACTION_PER_FRAME if is_first else 0
        for ch in self.weights.used_action_channel_ids:
            m[r0 : C.ACT_TOKENS_PER_CHUNK, ch] = 1.0
        ht = ttnn.from_torch(m.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        self._act_mask_cache[bool(is_first)] = ht
        return ht

    # ------------------------------------------------------------------ Warmup, Seal, & Trace Capture
    def warmup(self) -> float:
        """Eager-compile all 5 mesh stages, seal persistent buffer registry, & capture 5 sealed Metal traces."""
        import ttnn

        t0 = time.perf_counter()
        sh = self.shared
        put = ttnn.copy_host_to_device_tensor

        put(
            ttnn.from_torch(
                torch.zeros(2 * TILE, C.TXT_KV_SLOTS, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
            ),
            sh.txt_mask,
        )
        put(
            ttnn.from_torch(torch.zeros(C.VID_TOKENS_PER_CHUNK, C.PATCH_DIM), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT),
            sh.noise_vid,
        )
        put(
            ttnn.from_torch(torch.zeros(TILE, C.ACTION_DIM_PAD), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT),
            sh.noise_act,
        )
        cv, sv = self._get_rope_host(0, action_mode=False)
        ca, sa = self._get_rope_host(0, action_mode=True)
        put(cv, sh.cos_vid)
        put(sv, sh.sin_vid)
        put(ca, sh.cos_act)
        put(sa, sh.sin_act)
        put(self._get_act_mask_host(True), sh.act_mask)

        # Safe finite 1-step CTRL blocks for fast eager compile & trace capture
        put(
            build_ctrl_tensor(
                num_steps=1, do_pred_kv=False, is_first=True, active_kv=4, write_slot=0,
                guidance_scale=self.guidance_scale, deltas=torch.tensor([-1.0]),
            ),
            sh.ctrl_vid,
        )
        put(
            build_ctrl_tensor(
                num_steps=1, do_pred_kv=False, is_first=True, active_kv=5, write_slot=4,
                guidance_scale=1.0, deltas=torch.tensor([-1.0]),
            ),
            sh.ctrl_act,
        )
        put(build_ctrl_tensor(num_steps=1, active_kv=4, write_slot=0), sh.ctrl_vcom)
        put(build_ctrl_tensor(num_steps=1, active_kv=5, write_slot=4), sh.ctrl_acom)

        put(
            ttnn.from_torch(
                torch.zeros(16 * 64 * 2 * TILE, TILE, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
            ),
            self.vae_shared.pix,
        )
        vae_ctrl = torch.zeros(1, VAE_CTRL_WORDS, dtype=torch.int32)
        vae_ctrl[0, 0] = 1
        vae_ctrl[0, 1] = 1
        put(ttnn.from_torch(vae_ctrl, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), self.vae_shared.ctrl)
        ttnn.synchronize_device(self.mesh)

        stages = [
            ("vae_enc", self.vae_prog),
            ("vid_loop", self.vid_loop_prog),
            ("act_loop", self.act_loop_prog),
            ("vid_commit", self.vid_com_prog),
            ("act_commit", self.act_com_prog),
        ]

        # 1. Eager compile ALL 5 stages (synchronize between multi-chip launches!)
        for name, prog in stages:
            if name not in self.traces:
                prog.run()
                ttnn.synchronize_device(self.mesh)

        # 2. Seal persistent mesh buffer addresses!
        self.registry.seal()

        # 3. Capture ONE sealed Metal trace per stage across the mesh!
        for name, prog in stages:
            if name in self.traces:
                continue
            self.mesh.set_program_cache_misses_allowed(False)
            tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            try:
                prog.run()
            finally:
                ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
                self.mesh.set_program_cache_misses_allowed(True)
            ttnn.synchronize_device(self.mesh)
            self.traces[name] = tid

        if self._relax_affinity:
            relax_dispatch_affinity(self._keep_threads)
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

    def _replay_trace(self, name: str) -> float:
        import ttnn

        self.registry.verify()
        t0 = time.perf_counter()
        ttnn.execute_trace(self.mesh, self.traces[name], cq_id=0, blocking=False)
        ttnn.synchronize_device(self.mesh)
        return (time.perf_counter() - t0) * 1e3

    def _commit_kv_chunk(self, vid_latents: torch.Tensor, act_full_norm: torch.Tensor, frame_st_id: int) -> float:
        import ttnn

        put = ttnn.copy_host_to_device_tensor
        sh = self.shared

        v_slot, v_active, v_codes = self._kv_mgr.plan_video_commit()
        v_seq = C.patchify_video_latents(vid_latents)
        cv, sv = self._get_rope_host(frame_st_id, action_mode=False)
        put(ttnn.from_torch(v_seq, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), sh.noise_vid)
        put(cv, sh.cos_vid)
        put(sv, sh.sin_vid)
        put(build_ctrl_tensor(num_steps=1, active_kv=v_active, write_slot=v_slot, kv_codes=v_codes), sh.ctrl_vcom)
        t_v = self._replay_trace("vid_commit")

        a_slot, a_active, a_codes = self._kv_mgr.plan_action_commit()
        a_seq = torch.zeros(TILE, C.ACTION_DIM_PAD, dtype=torch.float32)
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
        verify_cross_chip: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], float, float]:
        import ttnn

        put = ttnn.copy_host_to_device_tensor
        sh = self.shared
        is_first = (frame_st_id == 0) and (init_latent is not None)

        gen = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        if video_noise is None:
            v_lat = torch.randn(
                1, C.IN_CHANNELS, C.FRAME_CHUNK_SIZE, C.LATENT_H, C.LATENT_W, generator=gen, dtype=torch.bfloat16
            ).float()
        else:
            v_lat = video_noise.float().clone()
        if is_first and init_latent is not None:
            v_lat[:, :, 0:1] = init_latent[:, :, 0:1].float()

        if action_noise is None:
            a_lat = torch.randn(
                1, C.ACTION_DIM, C.FRAME_CHUNK_SIZE, C.ACTION_PER_FRAME, 1, generator=gen, dtype=torch.bfloat16
            ).float()
        else:
            a_lat = action_noise.float().clone()
        if is_first:
            a_lat[:, :, 0:1] = 0.0
        unused = [i for i in range(C.ACTION_DIM) if i not in self.weights.used_action_channel_ids]
        a_lat[:, unused] = 0.0

        # Stage 1: LVA_TP_VIDEO_LOOP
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
            v_shards = ttnn.get_device_tensors(sh.out_vid)
            v_out_seq = ttnn.to_torch(v_shards[0]).float()[: C.VID_TOKENS_PER_CHUNK, : C.PATCH_DIM].clone()
            if verify_cross_chip:
                for c in range(1, self.tp_size):
                    other = ttnn.to_torch(v_shards[c]).float()[: C.VID_TOKENS_PER_CHUNK, : C.PATCH_DIM]
                    diff = float((v_out_seq - other).abs().max().item())
                    if diff > 1e-5:
                        raise RuntimeError(f"Cross-chip video divergence on coord {c}: max_diff={diff}")
            v_out: Optional[torch.Tensor] = C.unpatchify_video_latents(v_out_seq)
        else:
            v_out = None

        # Stage 2: LVA_TP_ACTION_LOOP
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
        a_shards = ttnn.get_device_tensors(sh.out_act)
        a_out_seq = ttnn.to_torch(a_shards[0]).float()[: C.ACT_TOKENS_PER_CHUNK, : C.ACTION_DIM].clone()
        if verify_cross_chip:
            for c in range(1, self.tp_size):
                other = ttnn.to_torch(a_shards[c]).float()[: C.ACT_TOKENS_PER_CHUNK, : C.ACTION_DIM]
                diff = float((a_out_seq - other).abs().max().item())
                if diff > 1e-5:
                    raise RuntimeError(f"Cross-chip action divergence on coord {c}: max_diff={diff}")
        a_out = (
            a_out_seq.reshape(C.FRAME_CHUNK_SIZE, C.ACTION_PER_FRAME, C.ACTION_DIM)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .unsqueeze(-1)
            .contiguous()
        )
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
        verify_cross_chip: bool = False,
    ) -> LingBotVATPChunkPrediction:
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
                verify_cross_chip=verify_cross_chip,
            )
            self._first_chunk = False
            cur_st_id = 0
        else:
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
                verify_cross_chip=verify_cross_chip,
            )

        self._executed_actions = actions_full
        used = list(self.weights.used_action_channel_ids)
        a = actions_full[:, used]
        if is_first:
            a = a[:, :, 1:]
        a_norm = a.squeeze(-1).flatten(2).transpose(1, 2).squeeze(0).contiguous().float()
        a_phys = C.unnormalize_actions_quantiles(a_norm, self.weights.action_q01, self.weights.action_q99)

        dev_ms = vae_dev_ms + kv_commit_ms + vid_ms + act_ms
        return LingBotVATPChunkPrediction(
            actions=a_phys.astype(np.float32),
            actions_norm=a_norm.numpy().astype(np.float32),
            actions_full_norm=actions_full,
            video_latents=v_latents if v_latents is not None else torch.empty(0),
            is_first_chunk=is_first,
            frame_st_id=cur_st_id,
            num_video_steps=self.num_video_steps,
            num_action_steps=self.num_action_steps,
            tp_size=self.tp_size,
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
    ) -> Tuple[np.ndarray, Optional[LingBotVATPChunkPrediction]]:
        chunk_pred: Optional[LingBotVATPChunkPrediction] = None
        if not self._started:
            self._started = True
            chunk_pred = self.predict_chunk(images=images, instruction=instruction, seed=seed, return_video=False)
            for k in range(chunk_pred.actions.shape[0]):
                self._action_queue.append(chunk_pred.actions[k])
            self._obs_buffer = []
        else:
            self._obs_buffer.append((images[0], images[1]))
            if len(self._action_queue) == 0:
                chunk_pred = self.predict_chunk(images=None, instruction=instruction, seed=seed, return_video=False)
                for k in range(chunk_pred.actions.shape[0]):
                    self._action_queue.append(chunk_pred.actions[k])
        return self._action_queue.popleft(), chunk_pred

    # ------------------------------------------------------------------ Benchmarking & Diagnostics
    def benchmark_stage(
        self,
        stage: str,
        *,
        num_steps: int = 5,
        active_kv: int = 14,
        do_pred_kv: bool = True,
        n_warmup: int = 2,
        n_iters: int = 8,
        pause_s: float = 0.025,
    ) -> Tuple[float, float, float]:
        import ttnn

        sh = self.shared
        put = ttnn.copy_host_to_device_tensor
        if stage == "vid_loop":
            self.reconfigure_runtime(num_video_steps=num_steps)
            v_active = max(4, min(int(active_kv), C.MAX_KV_TILES - 1))
            put(
                build_ctrl_tensor(
                    num_steps=num_steps, do_pred_kv=do_pred_kv, is_first=False,
                    active_kv=v_active, write_slot=v_active - 4,
                    pred_active_kv=v_active, pred_write_slot=v_active - 4,
                    guidance_scale=self.guidance_scale, deltas=sh.vid_deltas,
                ),
                sh.ctrl_vid,
            )
        elif stage == "act_loop":
            self.reconfigure_runtime(num_action_steps=num_steps)
            a_active = max(5, min(int(active_kv), C.MAX_KV_TILES))
            put(
                build_ctrl_tensor(
                    num_steps=num_steps, do_pred_kv=False, is_first=False,
                    active_kv=a_active, write_slot=a_active - 1,
                    guidance_scale=1.0, deltas=sh.act_deltas,
                ),
                sh.ctrl_act,
            )
        elif stage == "vid_commit":
            v_active = max(4, min(int(active_kv), C.MAX_KV_TILES - 1))
            put(build_ctrl_tensor(num_steps=1, active_kv=v_active, write_slot=0), sh.ctrl_vcom)
        elif stage == "act_commit":
            a_active = max(5, min(int(active_kv), C.MAX_KV_TILES))
            put(build_ctrl_tensor(num_steps=1, active_kv=a_active, write_slot=4), sh.ctrl_acom)
        ttnn.synchronize_device(self.mesh)

        for _ in range(n_warmup):
            self._replay_trace(stage)
            if pause_s > 0:
                time.sleep(pause_s)
        lats = []
        for _ in range(n_iters):
            lats.append(self._replay_trace(stage))
            if pause_s > 0:
                time.sleep(pause_s)
        arr = np.asarray(lats, dtype=np.float64)
        return (
            round(float(np.median(arr)), 2),
            round(float(np.percentile(arr, 10)), 2),
            round(float(np.percentile(arr, 90)), 2),
        )

    def benchmark_replay(
        self,
        *,
        num_video_steps: int,
        num_action_steps: int,
        active_kv: int = 14,
        include_kv_commit: bool = False,
        n_warmup: int = 3,
        n_iters: int = 10,
        pause_s: float = 0.025,
    ) -> Tuple[float, float, float]:
        import ttnn

        self.reconfigure_runtime(num_video_steps=num_video_steps, num_action_steps=num_action_steps)
        sh = self.shared
        put = ttnn.copy_host_to_device_tensor

        v_active = max(4, min(int(active_kv), C.MAX_KV_TILES - 1))
        a_active = min(v_active + 1, C.MAX_KV_TILES)
        put(
            build_ctrl_tensor(
                num_steps=num_video_steps, do_pred_kv=True, is_first=False,
                active_kv=v_active, write_slot=v_active - 4,
                pred_active_kv=v_active, pred_write_slot=v_active - 4,
                guidance_scale=self.guidance_scale, deltas=sh.vid_deltas,
            ),
            sh.ctrl_vid,
        )
        put(
            build_ctrl_tensor(
                num_steps=num_action_steps, do_pred_kv=False, is_first=False,
                active_kv=a_active, write_slot=a_active - 1,
                guidance_scale=1.0, deltas=sh.act_deltas,
            ),
            sh.ctrl_act,
        )
        if include_kv_commit:
            put(build_ctrl_tensor(num_steps=1, active_kv=v_active, write_slot=0), sh.ctrl_vcom)
            put(build_ctrl_tensor(num_steps=1, active_kv=a_active, write_slot=4), sh.ctrl_acom)
        ttnn.synchronize_device(self.mesh)

        def run_once() -> float:
            self.registry.verify()
            t0 = time.perf_counter()
            if include_kv_commit:
                ttnn.execute_trace(self.mesh, self.traces["vid_commit"], cq_id=0, blocking=False)
                ttnn.execute_trace(self.mesh, self.traces["act_commit"], cq_id=0, blocking=False)
            ttnn.execute_trace(self.mesh, self.traces["vid_loop"], cq_id=0, blocking=False)
            ttnn.execute_trace(self.mesh, self.traces["act_loop"], cq_id=0, blocking=False)
            ttnn.synchronize_device(self.mesh)
            return (time.perf_counter() - t0) * 1e3

        for _ in range(n_warmup):
            run_once()
            if pause_s > 0:
                time.sleep(pause_s)
        lats = []
        for _ in range(n_iters):
            lats.append(run_once())
            if pause_s > 0:
                time.sleep(pause_s)
        arr = np.asarray(lats, dtype=np.float64)
        return (
            round(float(np.median(arr)), 2),
            round(float(np.percentile(arr, 10)), 2),
            round(float(np.percentile(arr, 90)), 2),
        )

    def dram_breakdown_bytes_per_chip(self) -> Dict[str, int]:
        import ttnn

        bpe = {
            ttnn.float32: 4.0,
            ttnn.uint32: 4.0,
            ttnn.bfloat16: 2.0,
            ttnn.bfloat8_b: 1088.0 / 1024.0,
        }
        totals = {"dit_weights": 0, "kv_cache": 0, "vae": 0, "other": 0, "total": 0}
        for name, t in self.registry._buffers.items():
            if t.memory_config().buffer_type != ttnn.BufferType.DRAM:
                continue
            d0 = ttnn.get_device_tensors(t)[0]
            b = int(round(int(d0.volume()) * bpe.get(d0.dtype, 2.0)))
            totals["total"] += b
            if name.startswith("lva_tp_vae/"):
                totals["vae"] += b
            elif name.startswith("lva_tp/wl_") or name in (
                "lva_tp/lvec", "lva_tp/win_vid", "lva_tp/bin_vid", "lva_tp/wout_vid", "lva_tp/bout_vid",
                "lva_tp/win_act", "lva_tp/bin_act", "lva_tp/wout_act", "lva_tp/bout_act",
            ):
                totals["dit_weights"] += b
            elif name in ("lva_tp/k_cache", "lva_tp/v_cache", "lva_tp/k_txt", "lva_tp/v_txt"):
                totals["kv_cache"] += b
            else:
                totals["other"] += b
        return totals

    def info(self) -> Dict[str, Any]:
        dram = self.dram_breakdown_bytes_per_chip()
        return {
            "model": f"lingbot-va-tp{self.tp_size}",
            "weights_repo": self.weights.repo_id,
            "tp_size": self.tp_size,
            "parallel_mode": self.preset.parallel_mode,
            "mesh_shape": f"1x{self.tp_size}",
            "halves": [{"coord": h.coord, "east_x": h.east_x} for h in self.halves],
            "dispatch": self.dispatch_mode,
            "grid": f"{self.grid_x}x{self.grid_y}",
            "heads_per_chip": self.preset.heads_per_chip,
            "ffn_tiles_per_chip": self.preset.f_tiles_per_chip,
            "cam_parallel_vae": self.preset.cam_parallel_vae,
            "ar_fp32_action": self.preset.ar_fp32_action,
            "ar_fp32_video": self.preset.ar_fp32_video,
            "mm_fidelity": self.mm_fidelity,
            "att_fidelity": self.att_fidelity,
            "num_video_steps": self.num_video_steps,
            "num_action_steps": self.num_action_steps,
            "dram_gb_per_chip": {k: round(v / 1e9, 3) for k, v in dram.items()},
            "dram_gib_per_chip": {k: round(v / (1024.0**3), 3) for k, v in dram.items()},
            "kernel_digest": self.kernel_digest,
            "stages": [
                "LVA_TP_VAE_ENC",
                f"LVA_TP{self.tp_size}_VIDEO_LOOP",
                f"LVA_TP{self.tp_size}_ACTION_LOOP",
                f"LVA_TP{self.tp_size}_VIDEO_COMMIT",
                f"LVA_TP{self.tp_size}_ACTION_COMMIT",
            ],
        }

    def release_traces(self) -> None:
        import ttnn

        for tid in self.traces.values():
            try:
                ttnn.release_trace(self.mesh, tid)
            except Exception:
                pass
        self.traces.clear()

    def close(self) -> None:
        self.release_traces()
        self.registry.deallocate_all()
        if self._owns_mesh and self.mesh is not None:
            close_tp_mesh(self.mesh, self._prev_fabric)
            self.mesh = None
            self.device = None
