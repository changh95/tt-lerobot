# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unified persistent Blackhole megakernel for ``FineART-VLA`` (System 1 Actions + System 2 Subtask Text, ZERO UMD at import).

Runs BOTH hierarchical modes on a SINGLE Blackhole chip with ONE sealed ``PersistentBufferRegistry``,
shared SigLIP + PaliGemma-2B weight arenas, and shared 18 L1-resident ``bfp8`` KV caches:
  - **System 1 (Continuous Action Chunk)**: ``VISION`` + ``PREFIX_SYS1`` + ``FINEART_EXPERT`` (18L Gemma-300M AdaRMS)
    in ONE Metal trace replay per prompt bucket (supports runtime ``num_steps`` 1..10 without trace recapture!).
  - **System 2 (Subtask Text Generation)**: ``VISION`` + ``PREFIX_SYS2`` + ``SUBTASK_DECODE`` (1-col-per-bank 18L
    Gemma-2B KV-cache decoder + full 257,152-vocab on-device ``ct=4`` ``lm_head`` with ``<loc>``/FAST suppression
    and early EOS stop) in ONE unified Metal trace replay!
"""

from __future__ import annotations

import os
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    RuntimeRequest,
    f32_bits,
    kernel_source_digest,
    open_megakernel_device,
    resolve_dispatch_profile,
)

from . import config as C
from . import dec_geometry as D
from . import dec_host as DH
from . import dec_program as DP
from . import exp_geometry as G
from . import exp_host as EH
from . import exp_program as EP
from . import pe_geometry as P
from . import pe_host as PH
from . import pe_program as PP
from .exp_arena import ArenaBuilder, to_device_layout
from .weights import FineARTVLAPreprocessor, load_fineart_weights

PATCH_FEATURES = 608
_FAST_ACTION_VOCAB_SIZE = 1024


def round_up(x: int, m: int = G.TILE) -> int:
    return ((int(x) + m - 1) // m) * m


def all_kernel_sources() -> List[Path]:
    paths: List[Path] = []
    for d in (P.KDIR_PE, G.KDIR, D.KDIR_DEC):
        for fn in sorted(os.listdir(d)):
            if fn.endswith((".cpp", ".hpp")):
                paths.append(Path(d) / fn)
    return paths


def fineart_vla_kernel_digest() -> str:
    return kernel_source_digest(all_kernel_sources())


@dataclass
class _BucketPrograms:
    preset: C.FineARTPreset
    visions: List[PP.PrefixEngineProgram]
    prefix_sys1: Optional[PP.PrefixEngineProgram]
    prefix_sys2: Optional[PP.PrefixEngineProgram]
    expert: Optional[EP.FineARTExpertMegakernel]


_LIVE: "weakref.WeakSet[FineARTVLAMegakernel]" = weakref.WeakSet()


class FineARTVLAMegakernel:
    """Unified System 1 (Actions) + System 2 (Subtask Text) persistent Blackhole megakernel for FineART-VLA."""

    def __init__(
        self,
        cfg: Optional[C.FineARTVLAMegakernelConfig] = None,
        *,
        device: Any = None,
        weights_repo_or_path: Optional[Union[str, Path]] = None,
        device_id: Optional[int] = None,
        dispatch: Optional[str] = None,
        num_cameras: Optional[int] = None,
        action_horizon: Optional[int] = None,
        num_steps: Optional[int] = None,
        prompt_buckets: Optional[Sequence[int]] = None,
        lm_head_dtype: Optional[str] = None,
        enable_system1: Optional[bool] = None,
        enable_system2: Optional[bool] = None,
        kv_dram: Optional[bool] = None,
    ) -> None:
        import ttnn

        base = C.FineARTVLAMegakernelConfig() if cfg is None else cfg
        self.cfg = C.FineARTVLAMegakernelConfig(
            weights_repo_or_path=str(weights_repo_or_path or base.weights_repo_or_path),
            device_id=base.device_id if device_id is None else int(device_id),
            dispatch=base.dispatch if dispatch is None else dispatch,
            num_cameras=base.num_cameras if num_cameras is None else int(num_cameras),
            action_horizon=base.action_horizon if action_horizon is None else int(action_horizon),
            num_inference_steps=base.num_inference_steps if num_steps is None else int(num_steps),
            prompt_buckets=tuple(int(x) for x in (prompt_buckets or base.prompt_buckets)),
            enable_system1=base.enable_system1 if enable_system1 is None else bool(enable_system1),
            enable_system2=base.enable_system2 if enable_system2 is None else bool(enable_system2),
            lm_head_dtype=base.lm_head_dtype if lm_head_dtype is None else str(lm_head_dtype),
            kv_dram=base.kv_dram if kv_dram is None else bool(kv_dram),
            dec_mm_fidelity=base.dec_mm_fidelity,
            dec_att_fidelity=base.dec_att_fidelity,
            suppress_loc_tokens_default=base.suppress_loc_tokens_default,
            max_subtask_tokens=base.max_subtask_tokens,
            camera_keys=base.camera_keys,
        )

        self.weights_repo = self.cfg.weights_repo_or_path
        self.profile_name, self.dispatch_mode, self.ncol = resolve_dispatch_profile(self.cfg.dispatch)
        self.kernel_digest = fineart_vla_kernel_digest()

        # Load checkpoint weights + config once
        bundle = load_fineart_weights(self.weights_repo, fold=True)
        self.ckpt_dir = bundle.ckpt_dir
        self.ckpt_cfg = bundle.ckpt_cfg

        # Auto-detect camera count, camera keys, horizon, steps from checkpoint config.json
        in_feats = self.ckpt_cfg.get("input_features", {})
        vis_keys = tuple(k for k, v in in_feats.items() if isinstance(v, dict) and v.get("type") == "VISUAL")
        if vis_keys:
            self.camera_keys = vis_keys
        else:
            self.camera_keys = self.cfg.camera_keys
        self.cameras = int(self.cfg.num_cameras if self.cfg.num_cameras is not None else max(1, len(self.camera_keys)))
        self.horizon = int(
            self.cfg.action_horizon if self.cfg.action_horizon is not None else self.ckpt_cfg.get("chunk_size", 50)
        )
        self.action_dim_pad = int(self.ckpt_cfg.get("max_action_dim", 32))
        self.default_num_steps = int(
            self.cfg.num_inference_steps
            if self.cfg.num_inference_steps is not None
            else self.ckpt_cfg.get("num_inference_steps", 10)
        )
        self.suffix_rows = round_up(self.horizon, G.TILE)
        self.enable_system1 = bool(self.cfg.enable_system1)
        self.enable_system2 = bool(self.cfg.enable_system2)
        self.lm_bfp8 = self.cfg.lm_bfp8
        self.fast_skip_tokens = int(self.ckpt_cfg.get("fast_skip_tokens", 128))
        self.vocab_size = int(bundle.prefix.lm_head.shape[0])

        why = G.megakernel_refusal(self.default_num_steps, self.horizon)
        if why is not None:
            raise RuntimeError(f"fineart_vla megakernel refused: {why}")
        if self.cameras not in C.CAMERAS:
            raise RuntimeError(f"Unsupported num_cameras={self.cameras} (supported: {C.CAMERAS})")
        if self.action_dim_pad != 32:
            raise RuntimeError(f"Unsupported max_action_dim={self.action_dim_pad} (compiled for 32)")

        self.presets = [
            C.make_preset(self.cameras, int(L), self.suffix_rows, dispatch=self.dispatch_mode)
            for L in sorted(self.cfg.prompt_buckets)
        ]
        self.preset_by_bucket: Dict[int, C.FineARTPreset] = {p.prompt_len: p for p in self.presets}
        self.alloc_ps = C.alloc_pshape(self.presets)
        self.kv_dram = (
            C.kv_in_dram(self.presets, lm_bfp8=self.lm_bfp8, enable_system2=self.enable_system2)
            if self.cfg.kv_dram is None
            else bool(self.cfg.kv_dram)
        )

        # Open Blackhole device (strictly single chip, worker_l1_size cut, generous trace region)
        self._owns_device = device is None
        self.device = (
            open_megakernel_device(
                device_id=self.cfg.device_id,
                dispatch=self.dispatch_mode,
                trace_region_size=24_000_000,
            )
            if device is None
            else device
        )
        g = self.device.compute_with_storage_grid_size()
        if int(g.x) < self.ncol or int(g.y) < 10:
            if self._owns_device:
                ttnn.close_device(self.device)
            raise RuntimeError(f"Device grid {g.x}x{g.y} < required {self.ncol}x10")

        self._closed = False
        self.registry = PersistentBufferRegistry()
        self._sys1_traces: Dict[int, int] = {}
        self._sys2_full_traces: Dict[int, int] = {}
        self._sys2_prefill_traces: Dict[int, int] = {}
        self._sys2_decode_trace: Optional[int] = None
        self._l1_at_capture: Optional[Tuple[int, int, int]] = None

        self._last_tok_key: Optional[Tuple[int, bytes]] = None
        self._last_vmask_key: Optional[Tuple[int, bytes]] = None
        self._last_exp_att_key: Optional[Tuple[int, bytes]] = None
        self._exp_att_cache: Dict[Tuple[int, bytes], Tuple] = {}
        self._cur_exp_steps: int = self.default_num_steps
        self._exp_arena_cache: Dict[int, List[Tuple[Any, Any]]] = {}
        self._wall_clock_ticks_per_ms: float = 1_350_000.0

        self._tok_host = torch.zeros(1, self.alloc_ps.ntok, dtype=torch.int32)
        self._ctrl_host = torch.zeros(1, 16, dtype=torch.int32)
        self._exp_ctrl_host = torch.zeros(1, 16, dtype=torch.int32)
        self._noise_pad = torch.zeros(1, self.suffix_rows, 32, dtype=torch.bfloat16)

        # Build LeRobot-compatible FineART-VLA preprocessor/postprocessor
        self.preprocessor = FineARTVLAPreprocessor(
            self.ckpt_dir,
            ckpt_cfg=self.ckpt_cfg,
            tokenizer_name=str(self.ckpt_cfg.get("text_tokenizer_name", "google/paligemma-3b-pt-224")),
        )
        self.eos_token_id = self.preprocessor.eos_token_id

        # Allocate ALL persistent L1 & DRAM buffers BEFORE any Metal trace capture!
        l1, dram = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
        s = self.suffix_rows
        max_cache_rows = max(p.cache_rows for p in self.presets)
        cache_shape = [1, 1, max_cache_rows, 256]
        kv_mem = dram if self.kv_dram else l1

        self.pre_kv: List[Tuple[Any, Any]] = [
            (
                self.registry.register(
                    f"pre_kv.k.{li}",
                    ttnn.zeros(cache_shape, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=kv_mem),
                ),
                self.registry.register(
                    f"pre_kv.v.{li}",
                    ttnn.zeros(cache_shape, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=kv_mem),
                ),
            )
            for li in range(P.V_L)
        ]

        # Shared System 2 control + out_hidden DRAM buffers (also passed to PrefixEngineProgram)
        self.ctrl_buf = self.registry.register(
            "ctrl",
            ttnn.from_torch(
                torch.zeros(1, 16, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device,
                memory_config=dram,
            ),
        )
        self.out_hidden = self.registry.register(
            "out_hidden",
            ttnn.from_torch(
                torch.zeros(1, 2048, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device,
                memory_config=dram,
            ),
        )

        # System 1 L1/DRAM persistent buffers
        self.noise = self.registry.register(
            "exp.noise",
            ttnn.from_torch(torch.zeros(1, s, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=l1),
        )
        self.tables = tuple(
            self.registry.register(
                f"exp.rope.{name}",
                ttnn.from_torch(torch.zeros(1, 1, s, 256), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=l1),
            )
            for name in ("cosq", "sinq", "cosk", "sink")
        )
        self.out = self.registry.register(
            "exp.out",
            ttnn.allocate_tensor_on_device(ttnn.Shape([1, s, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, l1),
        )
        self.mask_width = max(p.prefix_keys for p in self.presets) + s
        self.exp_mask = self.registry.register(
            "exp.mask",
            ttnn.from_torch(
                torch.zeros(1, 1, 32, self.mask_width),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=dram,
            ),
        )

        # Shared Stage 1 (VISION) + Stage 2 (PREFIX) weights & scratch
        self.pe_tensors = PP.PrefixTensors(self.device, bundle.prefix, self.alloc_ps, self.registry)

        # Stage 3A (System 1: FINEART_EXPERT) arenas & programs
        self._exp_rope = EH.precompute_rope_cos_sin(head_dim=256, max_seq_len=2048, base=10000.0, bf16_inv_freq=True)
        self.exp_params: Optional[EH.ExpertParams] = None
        self._exp_builder: Optional[ArenaBuilder] = None
        self._first_exp: Optional[EP.FineARTExpertMegakernel] = None
        experts: Dict[int, EP.FineARTExpertMegakernel] = {}
        if self.enable_system1:
            self.exp_params = EH.expert_params(
                bundle.expert_raw,
                bundle.projections_raw,
                eps=1e-6,
                num_steps=self.default_num_steps,
                min_period=float(self.ckpt_cfg.get("min_period", 4e-3)),
                max_period=float(self.ckpt_cfg.get("max_period", 4.0)),
            )
            self._exp_builder = ArenaBuilder(self.exp_params, self.presets[0].shape)
            for p in self.presets:
                exp = EP.FineARTExpertMegakernel(
                    self.device,
                    self.exp_params,
                    p.shape,
                    self.registry,
                    arenas=None
                    if self._first_exp is None
                    else (self._first_exp.w8, self._first_exp.w16, self._first_exp.consts, self._first_exp.exp_ctrl),
                    kv_dram=self.kv_dram,
                    tag=p.name,
                )
                if self._first_exp is None:
                    self._first_exp = exp
                experts[p.prompt_len] = exp

        # Stage 3B (System 2: SUBTASK_DECODE) arenas & program
        self.bcols = D.discover_bank_columns(self.device)
        self.host_lm_head: Optional[DH.HostFullVocabLMHead] = None
        self.dec_tensors: Optional[DP.DecodeTensors] = None
        self.decode_prog: Optional[DP.SubtaskDecodeProgram] = None
        if self.enable_system2:
            self.host_lm_head = DH.HostFullVocabLMHead(
                bundle.prefix.lm_head,
                bundle.prefix.final_g,
                fast_skip_tokens=self.fast_skip_tokens,
            )
            self.dec_tensors = DP.DecodeTensors(
                self.device,
                bundle.prefix,
                self.registry,
                ncol=self.ncol,
                bcols=self.bcols,
                lm_bfp8=self.lm_bfp8,
                max_pos=max_cache_rows + D.MAX_SUBTASK_DECODE_STEPS + 64,
            )
            self.decode_prog = DP.SubtaskDecodeProgram(
                self.device,
                self.dec_tensors,
                ncol=self.ncol,
                mm_fidelity=self.cfg.dec_mm_fidelity,
                att_fidelity=self.cfg.dec_att_fidelity,
            )

        # Free CPU bundle tensors (large safetensors copies no longer needed!)
        del bundle

        # Build per-bucket VISION + PREFIX_SYS1 + PREFIX_SYS2 + FINEART_EXPERT programs
        self.buckets: Dict[int, _BucketPrograms] = {}
        for p in self.presets:
            visions = [
                PP.PrefixEngineProgram(
                    self.device,
                    self.pe_tensors,
                    p.pshape,
                    PP.VISION_OPS,
                    self.registry,
                    group=grp,
                    tag=f"vis_l{p.prompt_len}_g{gi}",
                )
                for gi, grp in enumerate(P.vision_groups(p.pshape.img))
            ]
            p_sys1 = (
                PP.PrefixEngineProgram(
                    self.device,
                    self.pe_tensors,
                    p.pshape,
                    PP.PREFIX_SYS1_OPS,
                    self.registry,
                    tag=f"pfx1_l{p.prompt_len}",
                )
                if self.enable_system1
                else None
            )
            p_sys2 = (
                PP.PrefixEngineProgram(
                    self.device,
                    self.pe_tensors,
                    p.pshape,
                    PP.PREFIX_SYS2_OPS,
                    self.registry,
                    tag=f"pfx2_l{p.prompt_len}",
                )
                if self.enable_system2
                else None
            )
            self.buckets[p.prompt_len] = _BucketPrograms(
                preset=p,
                visions=visions,
                prefix_sys1=p_sys1,
                prefix_sys2=p_sys2,
                expert=experts.get(p.prompt_len),
            )

        self.default_noise = torch.randn(1, self.horizon, self.action_dim_pad)
        _LIVE.add(self)

    @classmethod
    def from_pretrained(
        cls,
        weights_repo_or_path: Union[str, Path] = "lerobot/FineART-VLA-subtask-midtrained",
        **kwargs: Any,
    ) -> "FineARTVLAMegakernel":
        return cls(weights_repo_or_path=weights_repo_or_path, **kwargs)

    # ------------------------------------------------------------------ L1 & bucket helpers
    def l1_signature(self) -> Tuple[int, int, int]:
        import ttnn

        mv = ttnn.get_memory_view(self.device, ttnn.BufferType.L1)
        return (
            int(mv.total_bytes_allocated_per_bank),
            int(mv.largest_contiguous_bytes_free_per_bank),
            len(mv.block_table),
        )

    def select_bucket(self, n_tokens: int, prompt_bucket: Optional[int] = None) -> int:
        if prompt_bucket is not None:
            L = int(prompt_bucket)
            if L not in self.preset_by_bucket:
                raise ValueError(f"prompt_bucket={L} not compiled (available: {sorted(self.preset_by_bucket)})")
            if n_tokens > L:
                raise ValueError(f"prompt_bucket={L} cannot hold {n_tokens} tokens")
            return L
        for p in self.presets:
            if p.prompt_len >= n_tokens:
                return p.prompt_len
        raise ValueError(f"Prompt has {n_tokens} tokens > max bucket {self.presets[-1].prompt_len}")

    # ------------------------------------------------------------------ Dynamic System 1 num_steps (zero trace recapture!)
    def _update_expert_steps_if_needed(self, num_steps: int) -> None:
        import ttnn

        steps = int(num_steps)
        if steps == self._cur_exp_steps:
            return
        if not 1 <= steps <= self.default_num_steps:
            raise ValueError(
                f"num_steps={steps} outside allocated slot range 1..{self.default_num_steps} "
                "(reconstruct with larger num_steps if needed)"
            )
        assert self._exp_builder is not None and self._first_exp is not None
        cached = self._exp_arena_cache.get(steps)
        if cached is None:
            host_pairs = []
            for a8, a16 in self._exp_builder.build_steps_for(steps):
                h8 = ttnn.from_torch(to_device_layout(a8), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
                h16 = ttnn.from_torch(to_device_layout(a16).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
                host_pairs.append((h8, h16))
            self._exp_arena_cache[steps] = host_pairs
            cached = host_pairs
        for s, (h8, h16) in enumerate(cached):
            ttnn.copy_host_to_device_tensor(h8, self._first_exp.w8[s])
            ttnn.copy_host_to_device_tensor(h16, self._first_exp.w16[s])
        dt_u32 = f32_bits(-1.0 / float(steps))
        self._exp_ctrl_host.zero_()
        self._exp_ctrl_host[0, 0] = G.N_LAYERS * steps
        self._exp_ctrl_host[0, 1] = dt_u32 if dt_u32 < (1 << 31) else dt_u32 - (1 << 32)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(self._exp_ctrl_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self._first_exp.exp_ctrl,
        )
        self._cur_exp_steps = steps

    def _write_dec_ctrl(
        self,
        token_id: int,
        step: int,
        cur_pos: int,
        ptv: int,
        last_row: int,
        *,
        max_steps: int = 1,
        mode: int = D.MODE_WRITE_HIDDEN,
        suppress_loc_tokens: bool = True,
        min_new_tokens: int = 0,
    ) -> None:
        import ttnn

        fast_lo = self.vocab_size - 1 - self.fast_skip_tokens - (_FAST_ACTION_VOCAB_SIZE - 1)
        sup_lo = 256000 if suppress_loc_tokens else self.vocab_size
        sup_hi = 257024 if suppress_loc_tokens else self.vocab_size
        self._ctrl_host.zero_()
        self._ctrl_host[0, 0] = int(token_id)
        self._ctrl_host[0, 1] = int(step)
        self._ctrl_host[0, 2] = int(cur_pos)
        self._ctrl_host[0, 3] = int(ptv)
        self._ctrl_host[0, 4] = int(last_row)
        self._ctrl_host[0, 5] = int(max_steps)
        self._ctrl_host[0, 6] = int(mode)
        self._ctrl_host[0, 7] = int(self.eos_token_id)
        self._ctrl_host[0, 8] = int(self.vocab_size)
        self._ctrl_host[0, 9] = int(sup_lo)
        self._ctrl_host[0, 10] = int(sup_hi)
        self._ctrl_host[0, 11] = int(fast_lo)
        self._ctrl_host[0, 12] = int(min_new_tokens)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(self._ctrl_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self.ctrl_buf,
        )

    # ------------------------------------------------------------------ Device ops & Metal trace capture
    def _run_visions(self, bucket: int) -> None:
        for v in self.buckets[bucket].visions:
            v.run(self.pre_kv, self.ctrl_buf, self.out_hidden)

    def _run_sys1_ops(self, bucket: int) -> None:
        b = self.buckets[bucket]
        assert b.prefix_sys1 is not None and b.expert is not None
        self._run_visions(bucket)
        b.prefix_sys1.run(self.pre_kv, self.ctrl_buf, self.out_hidden)
        b.expert.run(self.pre_kv, self.exp_mask, self.tables, self.noise, self.out)

    def _run_sys2_prefill_ops(self, bucket: int) -> None:
        b = self.buckets[bucket]
        assert b.prefix_sys2 is not None
        self._run_visions(bucket)
        b.prefix_sys2.run(self.pre_kv, self.ctrl_buf, self.out_hidden)

    def _run_sys2_decode_op(self) -> None:
        assert self.decode_prog is not None
        self.decode_prog.run(self.pre_kv, self.pe_tensors.embed, self.pe_tensors.vmask, self.ctrl_buf, self.out_hidden)

    def _capture_trace(self, fn) -> int:
        import ttnn

        tid = ttnn.begin_trace_capture(self.device, cq_id=0)
        try:
            fn()
        except BaseException:
            ttnn.end_trace_capture(self.device, tid, cq_id=0)
            ttnn.release_trace(self.device, tid)
            raise
        ttnn.end_trace_capture(self.device, tid, cq_id=0)
        ttnn.synchronize_device(self.device)
        sig = self.l1_signature()
        if self._l1_at_capture is not None and sig != self._l1_at_capture:
            ttnn.release_trace(self.device, tid)
            raise RuntimeError(f"L1 state changed between trace captures: {self._l1_at_capture} -> {sig}")
        self._l1_at_capture = sig
        return tid

    def warmup(self, prompt_buckets: Optional[Sequence[int]] = None) -> None:
        """Eagerly compile all programs, seal persistent buffers, capture Metal traces & calibrate wall clock."""
        import ttnn

        self._check_open()
        buckets = sorted(self.buckets.keys()) if prompt_buckets is None else [int(x) for x in prompt_buckets]

        # 1. Eager compile pass BEFORE capturing any trace
        first_p = self.preset_by_bucket[buckets[0]]
        for L in buckets:
            p = self.preset_by_bucket[L]
            if self.enable_system1 and L not in self._sys1_traces:
                self._run_sys1_ops(L)
            if self.enable_system2 and L not in self._sys2_prefill_traces:
                self._write_dec_ctrl(
                    self.preprocessor.bos_token_id,
                    0,
                    self.cameras * 256,
                    p.pshape.ptv,
                    self.cameras * 256,
                    max_steps=1,
                    mode=D.MODE_WRITE_HIDDEN,
                )
                self._run_sys2_prefill_ops(L)
        if self.enable_system2 and self._sys2_decode_trace is None:
            self._write_dec_ctrl(
                self.preprocessor.bos_token_id,
                0,
                self.cameras * 256,
                first_p.pshape.ptv,
                self.cameras * 256,
                max_steps=1,
                mode=D.MODE_WRITE_HIDDEN,
            )
            self._run_sys2_decode_op()
        ttnn.synchronize_device(self.device)

        # 2. Seal fixed persistent buffer addresses
        self.registry.seal()

        # 3. Capture unified Metal traces
        for L in buckets:
            if self.enable_system1 and L not in self._sys1_traces:
                self._sys1_traces[L] = self._capture_trace(lambda _L=L: self._run_sys1_ops(_L))
            if self.enable_system2 and L not in self._sys2_prefill_traces:
                self._sys2_prefill_traces[L] = self._capture_trace(lambda _L=L: self._run_sys2_prefill_ops(_L))
            if self.enable_system2 and L not in self._sys2_full_traces:
                self._sys2_full_traces[L] = self._capture_trace(
                    lambda _L=L: (self._run_sys2_prefill_ops(_L), self._run_sys2_decode_op())
                )
        if self.enable_system2 and self._sys2_decode_trace is None:
            self._sys2_decode_trace = self._capture_trace(self._run_sys2_decode_op)

        # 4. Calibrate on-device wall clock ticks/ms (for exact prefill vs decode breakdown in unified trace!)
        if self.enable_system2 and self.dec_tensors is not None:
            self._write_dec_ctrl(
                self.preprocessor.bos_token_id,
                0,
                self.cameras * 256,
                first_p.pshape.ptv,
                self.cameras * 256,
                max_steps=4,
                mode=D.MODE_LOOP_LMHEAD,
            )
            t0 = time.perf_counter()
            ttnn.execute_trace(self.device, self._sys2_decode_trace, cq_id=0, blocking=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            raw = ttnn.to_torch(self.dec_tensors.out_tokens).reshape(-1).to(torch.int64)
            ticks = int((int(raw[3]) - int(raw[1])) & 0xFFFFFFFF)
            if dt_ms > 1.0 and ticks > 100_000:
                self._wall_clock_ticks_per_ms = float(ticks) / dt_ms

    # ------------------------------------------------------------------ Shared input staging
    def _upload_images_and_prompt(
        self,
        images: Union[torch.Tensor, Sequence[torch.Tensor]],
        lang_tokens: torch.Tensor,
        lang_masks: Optional[torch.Tensor],
        prompt_bucket: Optional[int],
    ) -> Tuple[int, C.FineARTPreset, int, torch.Tensor]:
        import ttnn

        if isinstance(images, torch.Tensor) and images.ndim == 4:
            if images.shape[0] != self.cameras:
                raise ValueError(f"Expected {self.cameras} camera images, got {images.shape[0]}")
            pixels = images.to(torch.bfloat16) if images.dtype != torch.bfloat16 else images
        else:
            if len(images) != self.cameras:
                raise ValueError(f"Expected {self.cameras} camera images, got {len(images)}")
            pixels = torch.cat([torch.as_tensor(im).reshape(1, 3, 224, 224).to(torch.bfloat16) for im in images], dim=0)

        toks = torch.as_tensor(lang_tokens).reshape(-1).long()
        lmask = (toks != 0) if lang_masks is None else torch.as_tensor(lang_masks).reshape(-1).bool()
        n_valid = int(lmask.sum().item())
        if n_valid == 0 or not bool(lmask[:n_valid].all()):
            raise ValueError("lang_masks must mark a non-empty right-padded prompt")

        bucket = self.select_bucket(n_valid, prompt_bucket)
        preset = self.preset_by_bucket[bucket]

        # 1. Camera im2col patches [cameras*256, 608] bf16
        im2 = PH.im2col_patches(pixels, 14, pad_to=PATCH_FEATURES).reshape(self.cameras * 256, PATCH_FEATURES)
        if im2.shape[0] < self.pe_tensors.im2col.shape[0]:
            im2 = F.pad(im2, (0, 0, 0, self.pe_tensors.im2col.shape[0] - im2.shape[0]))
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(im2, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            self.pe_tensors.im2col,
        )

        # 2. Prompt tokens [1, alloc_ntok] uint32 ROW_MAJOR (cached when identical)
        self._tok_host.zero_()
        self._tok_host[0, :n_valid] = toks[:n_valid].to(torch.int32)
        tkey = (bucket, self._tok_host.numpy().tobytes())
        if tkey != self._last_tok_key:
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(self._tok_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
                self.pe_tensors.tokens,
            )
            self._last_tok_key = tkey

        # 3. Prefix valid mask [1, cameras*256 + bucket] & VLM key mask (cached when identical)
        lmask_b = torch.zeros((1, bucket), dtype=torch.bool)
        lmask_b[0, :n_valid] = True
        valid = PH.prefix_valid_mask(self.cameras, lmask_b)
        vkey = (bucket, valid.numpy().tobytes())
        if vkey != self._last_vmask_key:
            vmask = PH.vlm_key_mask(valid.reshape(-1), preset.pshape)
            pad_w = self.alloc_ps.ptv * 32 - vmask.shape[1]
            if pad_w > 0:
                vmask = F.pad(vmask, (0, pad_w), value=PH.MASK_NEG)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(vmask.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                self.pe_tensors.vmask,
            )
            self._last_vmask_key = vkey

        return bucket, preset, n_valid, valid

    # ------------------------------------------------------------------ SYSTEM 1: Continuous Action Chunk
    def sample_actions(
        self,
        images: Union[torch.Tensor, Sequence[torch.Tensor]],
        lang_tokens: torch.Tensor,
        lang_masks: Optional[torch.Tensor] = None,
        *,
        noise: Optional[torch.Tensor] = None,
        request: Optional[RuntimeRequest] = None,
        prompt_bucket: Optional[int] = None,
        num_steps: Optional[int] = None,
        return_info: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        """Run System 1 (VISION + PREFIX_SYS1 + FINEART_EXPERT) -> normalized actions ``[1, H, 32]`` fp32."""
        import ttnn

        self._check_open()
        if not self.enable_system1:
            raise RuntimeError("System 1 is disabled on this FineARTVLAMegakernel instance")

        req_steps = int(
            num_steps
            if num_steps is not None
            else (request.num_steps if request is not None else self.default_num_steps)
        )
        req_bucket = (
            prompt_bucket
            if prompt_bucket is not None
            else (request.prompt_bucket if request is not None and request.prompt_bucket > 0 else None)
        )
        if noise is None:
            if request is not None and request.seed is not None:
                gen = torch.Generator().manual_seed(int(request.seed))
                noise_t = torch.randn(1, self.horizon, self.action_dim_pad, generator=gen)
            else:
                noise_t = self.default_noise
        else:
            noise_t = torch.as_tensor(noise, dtype=torch.float32).reshape(1, self.horizon, self.action_dim_pad)

        t0 = time.perf_counter()
        bucket, preset, n_valid, valid = self._upload_images_and_prompt(images, lang_tokens, lang_masks, req_bucket)
        if bucket not in self._sys1_traces:
            self.warmup([bucket])
        self._update_expert_steps_if_needed(req_steps)

        # Upload padded noise [1, suffix_rows, 32] bf16
        self._noise_pad.zero_()
        self._noise_pad[0, : self.horizon, :].copy_(noise_t[0].to(torch.bfloat16))
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(self._noise_pad, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            self.noise,
        )

        # Upload expert mask + RoPE tables (cached per (bucket, valid_bytes))
        ekey = (bucket, valid.numpy().tobytes())
        if ekey != self._last_exp_att_key:
            cached = self._exp_att_cache.get(ekey)
            if cached is None:
                cos, sin = self._exp_rope
                att = EH.attention_inputs_fineart(
                    valid,
                    action_horizon=self.horizon,
                    suffix_rows=self.suffix_rows,
                    prefix_keys=preset.prefix_keys,
                    cos=cos,
                    sin=sin,
                    scale=1.0 / 16.0,
                )
                em = att["exp_mask"]
                if em.shape[-1] < self.mask_width:
                    em = F.pad(em, (0, self.mask_width - em.shape[-1]), value=PH.MASK_NEG)
                cached = (
                    ttnn.from_torch(em.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                    tuple(
                        ttnn.from_torch(att[nm].to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
                        for nm in ("cosq", "sinq", "cosk", "sink")
                    ),
                )
                if len(self._exp_att_cache) < 64:
                    self._exp_att_cache[ekey] = cached
            em_h, tab_hs = cached
            ttnn.copy_host_to_device_tensor(em_h, self.exp_mask)
            for src_h, dev in zip(tab_hs, self.tables):
                ttnn.copy_host_to_device_tensor(src_h, dev)
            self._last_exp_att_key = ekey

        self.registry.verify()
        t_dev0 = time.perf_counter()
        ttnn.execute_trace(self.device, self._sys1_traces[bucket], cq_id=0, blocking=True)
        out_host = ttnn.to_torch(self.out).float()
        t_dev_ms = (time.perf_counter() - t_dev0) * 1000.0
        t_total_ms = (time.perf_counter() - t0) * 1000.0

        actions = out_host[:, : self.horizon, :].contiguous()
        if return_info:
            return actions, {
                "prompt_bucket": bucket,
                "n_valid_tokens": n_valid,
                "num_steps": req_steps,
                "device_ms": round(t_dev_ms, 3),
                "total_ms": round(t_total_ms, 3),
            }
        return actions

    def predict_actions(
        self,
        images_rgb: Sequence[Union[np.ndarray, torch.Tensor]],
        subtask: str,
        state: Union[np.ndarray, torch.Tensor, Sequence[float]],
        *,
        noise: Optional[torch.Tensor] = None,
        seed: Optional[int] = None,
        num_steps: Optional[int] = None,
        prompt_bucket: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """High-level System 1 API: raw RGB images + subtask + 14D state -> ``(unnormalized [50, 14], info)``."""
        t0 = time.perf_counter()
        imgs = self.preprocessor.preprocess_images_batch(images_rgb)
        toks, mask = self.preprocessor.tokenize_low_level(subtask, state)
        steps = int(num_steps if num_steps is not None else self.default_num_steps)
        req = RuntimeRequest(num_steps=steps, dt=-1.0 / float(steps), prompt_bucket=0, seed=seed)
        raw_actions, info = self.sample_actions(
            imgs,
            toks,
            mask,
            noise=noise,
            request=req,
            prompt_bucket=prompt_bucket,
            num_steps=steps,
            return_info=True,
        )
        chunk = self.preprocessor.postprocess_actions(raw_actions)
        info["e2e_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return chunk, info

    # ------------------------------------------------------------------ SYSTEM 2: Subtask Text Generation
    def generate_subtask_tokens(
        self,
        images: Union[torch.Tensor, Sequence[torch.Tensor]],
        lang_tokens: torch.Tensor,
        lang_masks: Optional[torch.Tensor] = None,
        *,
        max_new_tokens: Optional[int] = None,
        min_new_tokens: int = 0,
        temperature: float = 0.0,
        top_p: float = 1.0,
        suppress_loc_tokens: Optional[bool] = None,
        prompt_bucket: Optional[int] = None,
        return_hiddens: bool = False,
    ) -> Tuple[List[int], Dict[str, Any]]:
        """Run System 2 (VISION + PREFIX_SYS2 + SUBTASK_DECODE) -> ``(token_ids, info)``."""
        import ttnn

        self._check_open()
        if not self.enable_system2 or self.dec_tensors is None or self.host_lm_head is None:
            raise RuntimeError("System 2 is disabled on this FineARTVLAMegakernel instance")

        max_toks = int(self.cfg.max_subtask_tokens if max_new_tokens is None else max_new_tokens)
        if max_toks > D.MAX_SUBTASK_DECODE_STEPS:
            raise ValueError(f"max_new_tokens={max_toks} > compiled max {D.MAX_SUBTASK_DECODE_STEPS}")
        sup_loc = self.cfg.suppress_loc_tokens_default if suppress_loc_tokens is None else bool(suppress_loc_tokens)

        use_on_device_loop = temperature <= 0.0 and not return_hiddens
        mode = (
            (D.MODE_INIT_LMHEAD | D.MODE_LOOP_LMHEAD | D.MODE_STOP_ON_EOS)
            if use_on_device_loop
            else D.MODE_WRITE_HIDDEN
        )

        t0 = time.perf_counter()
        bucket, preset, n_valid, _ = self._upload_images_and_prompt(images, lang_tokens, lang_masks, prompt_bucket)
        ptv = preset.pshape.ptv
        # FineART-VLA predicts tok_0 from the LAST VALID PROMPT POSITION (no appended BOS!)
        last_row = self.cameras * 256 + n_valid - 1

        if bucket not in self._sys2_full_traces or self._sys2_decode_trace is None:
            self.warmup([bucket])

        self._write_dec_ctrl(
            self.preprocessor.bos_token_id,
            0,
            last_row,
            ptv,
            last_row,
            max_steps=max_toks,
            mode=mode,
            suppress_loc_tokens=sup_loc,
            min_new_tokens=min_new_tokens,
        )
        self.registry.verify()

        if use_on_device_loop:
            t_dev0 = time.perf_counter()
            ttnn.execute_trace(self.device, self._sys2_full_traces[bucket], cq_id=0, blocking=True)
            raw = ttnn.to_torch(self.dec_tensors.out_tokens).reshape(-1).to(torch.int64)
            t_dev_ms = (time.perf_counter() - t_dev0) * 1000.0
            t_total_ms = (time.perf_counter() - t0) * 1000.0

            n_gen = max(1, min(int(raw[0].item()), max_toks))
            generated = [int(raw[4 + i].item()) for i in range(n_gen)]
            n_dec = max(0, n_gen - 1)
            ticks_dec = int((int(raw[3].item()) - int(raw[2].item())) & 0xFFFFFFFF)
            t_dec_ms = float(ticks_dec) / self._wall_clock_ticks_per_ms if n_dec > 0 else 0.0
            t_dec_ms = min(t_dec_ms, t_dev_ms)
            t_pre_ms = max(0.0, t_dev_ms - t_dec_ms)
            per_tok_ms = (t_dec_ms / n_dec) if n_dec > 0 else 0.0

            # Bytes streamed per decode step (18L bfp8 + 257k lm_head)
            lm_bytes = (
                self.dec_tensors.w_lm.shape[-2]
                * self.dec_tensors.w_lm.shape[-1]
                * (1088 / 1024.0 if self.lm_bfp8 else 2.0)
            )
            step_bytes = 18 * 8 * 840 * 16 * 1088 + lm_bytes
            dec_gbps = (step_bytes / 1e9) / (per_tok_ms / 1e3) if per_tok_ms > 0 else 0.0

            return generated, {
                "prompt_bucket": bucket,
                "ptv": ptv,
                "last_row": last_row,
                "n_tokens": len(generated),
                "n_decode_steps": n_dec,
                "prefill_ms": round(t_pre_ms, 3),
                "decode_ms": round(t_dec_ms, 3),
                "per_token_ms": round(per_tok_ms, 3),
                "decode_gbps": round(dec_gbps, 1),
                "lm_head_dtype": "bfp8" if self.lm_bfp8 else "bf16",
                "device_ms": round(t_dev_ms, 3),
                "total_ms": round(t_total_ms, 3),
            }

        # Fallback host-driven loop (temperature > 0, top_p < 1.0, or return_hiddens=True)
        t_pre0 = time.perf_counter()
        ttnn.execute_trace(self.device, self._sys2_prefill_traces[bucket], cq_id=0, blocking=True)
        h0 = ttnn.to_torch(self.out_hidden).float().reshape(2048)
        tok = self.host_lm_head.sample_next(
            h0,
            temperature=temperature,
            top_p=top_p,
            suppress_loc_tokens=sup_loc,
            eos_token_id=self.eos_token_id,
            block_eos=(0 < min_new_tokens),
        )
        t_pre_ms = (time.perf_counter() - t_pre0) * 1000.0

        generated = [tok]
        hiddens = [h0 * self.host_lm_head.final_g] if return_hiddens else []
        step_lats: List[float] = []

        t_dec0 = time.perf_counter()
        if tok != self.eos_token_id:
            for step in range(max_toks - 1):
                t_s0 = time.perf_counter()
                cur_pos = last_row + 1 + step
                self._write_dec_ctrl(
                    tok,
                    step,
                    cur_pos,
                    ptv,
                    last_row,
                    max_steps=1,
                    mode=D.MODE_WRITE_HIDDEN,
                    suppress_loc_tokens=sup_loc,
                    min_new_tokens=min_new_tokens,
                )
                ttnn.execute_trace(self.device, self._sys2_decode_trace, cq_id=0, blocking=True)
                hs = ttnn.to_torch(self.out_hidden).float().reshape(2048)
                tok = self.host_lm_head.sample_next(
                    hs,
                    temperature=temperature,
                    top_p=top_p,
                    suppress_loc_tokens=sup_loc,
                    eos_token_id=self.eos_token_id,
                    block_eos=(len(generated) < min_new_tokens),
                )
                step_lats.append((time.perf_counter() - t_s0) * 1000.0)
                generated.append(tok)
                if return_hiddens:
                    hiddens.append(hs * self.host_lm_head.final_g)
                if tok == self.eos_token_id:
                    break
        t_dec_ms = (time.perf_counter() - t_dec0) * 1000.0
        t_total_ms = (time.perf_counter() - t0) * 1000.0

        info: Dict[str, Any] = {
            "prompt_bucket": bucket,
            "ptv": ptv,
            "last_row": last_row,
            "n_tokens": len(generated),
            "n_decode_steps": len(step_lats),
            "prefill_ms": round(t_pre_ms, 3),
            "decode_ms": round(t_dec_ms, 3),
            "per_token_ms": round(float(sum(step_lats) / max(1, len(step_lats))), 3),
            "device_ms": round(t_pre_ms + t_dec_ms, 3),
            "total_ms": round(t_total_ms, 3),
        }
        if return_hiddens:
            info["hiddens"] = torch.stack(hiddens, dim=0)
        return generated, info

    def generate_subtask(
        self,
        images_rgb: Sequence[Union[np.ndarray, torch.Tensor]],
        task: str,
        *,
        max_new_tokens: Optional[int] = None,
        min_new_tokens: int = 0,
        temperature: float = 0.0,
        top_p: float = 1.0,
        suppress_loc_tokens: Optional[bool] = None,
        prompt_bucket: Optional[int] = None,
        return_hiddens: bool = False,
    ) -> Tuple[str, List[int], Dict[str, Any]]:
        """High-level System 2 API: raw RGB images + task -> ``(subtask_text, token_ids, info)``."""
        t0 = time.perf_counter()
        imgs = self.preprocessor.preprocess_images_batch(images_rgb)
        toks, mask = self.preprocessor.tokenize_high_level(task)
        gen_ids, info = self.generate_subtask_tokens(
            imgs,
            toks,
            mask,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            temperature=temperature,
            top_p=top_p,
            suppress_loc_tokens=suppress_loc_tokens,
            prompt_bucket=prompt_bucket,
            return_hiddens=return_hiddens,
        )
        text = self.preprocessor.decode_subtask(gen_ids)
        info["e2e_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return text, gen_ids, info

    # ------------------------------------------------------------------ HIERARCHICAL: System 2 -> System 1
    def predict_hierarchical(
        self,
        images_rgb: Sequence[Union[np.ndarray, torch.Tensor]],
        task: str,
        state: Union[np.ndarray, torch.Tensor, Sequence[float]],
        *,
        replan_subtask: bool = True,
        cached_subtask: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        suppress_loc_tokens: Optional[bool] = None,
        noise: Optional[torch.Tensor] = None,
        seed: Optional[int] = None,
        num_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run System 2 subtask planning (if ``replan_subtask``) followed by System 1 continuous action chunk!"""
        t0 = time.perf_counter()
        imgs = self.preprocessor.preprocess_images_batch(images_rgb)
        sub_info: Dict[str, Any] = {}
        sub_ids: List[int] = []
        if replan_subtask or not cached_subtask:
            hl_toks, hl_mask = self.preprocessor.tokenize_high_level(task)
            sub_ids, sub_info = self.generate_subtask_tokens(
                imgs,
                hl_toks,
                hl_mask,
                max_new_tokens=max_new_tokens,
                suppress_loc_tokens=suppress_loc_tokens,
            )
            subtask = self.preprocessor.decode_subtask(sub_ids)
        else:
            subtask = str(cached_subtask)

        active_subtask = subtask if subtask else task
        ll_toks, ll_mask = self.preprocessor.tokenize_low_level(active_subtask, state)
        steps = int(num_steps if num_steps is not None else self.default_num_steps)
        req = RuntimeRequest(num_steps=steps, dt=-1.0 / float(steps), prompt_bucket=0, seed=seed)
        raw_actions, act_info = self.sample_actions(
            imgs,
            ll_toks,
            ll_mask,
            noise=noise,
            request=req,
            num_steps=steps,
            return_info=True,
        )
        actions = self.preprocessor.postprocess_actions(raw_actions)
        return {
            "task": task,
            "subtask": subtask,
            "subtask_ids": sub_ids,
            "actions": actions,
            "actions_norm": raw_actions,
            "system2_info": sub_info,
            "system1_info": act_info,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    # ------------------------------------------------------------------ Benchmarks & Info
    def benchmark_replay(
        self,
        *,
        sys1_buckets: Optional[Sequence[int]] = None,
        sys2_decode_tokens: int = 16,
        n_warmup: int = 3,
        n_iters: int = 20,
        num_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Measure pure Metal trace replay latencies for System 1 (all buckets + isolated stages) & System 2."""
        import ttnn

        self._check_open()
        steps = int(self.default_num_steps if num_steps is None else num_steps)
        buckets = sorted(self.buckets.keys()) if sys1_buckets is None else [int(x) for x in sys1_buckets]
        self.warmup(buckets)

        def measure_trace(tid: int, n_w: int = n_warmup, n_i: int = n_iters) -> Dict[str, float]:
            for _ in range(n_w):
                ttnn.execute_trace(self.device, tid, cq_id=0, blocking=True)
            lats = []
            for _ in range(n_i):
                t0 = time.perf_counter()
                ttnn.execute_trace(self.device, tid, cq_id=0, blocking=True)
                lats.append((time.perf_counter() - t0) * 1000.0)
            arr = np.asarray(lats, dtype=np.float64)
            return {
                "median_ms": round(float(np.median(arr)), 3),
                "p10_ms": round(float(np.percentile(arr, 10)), 3),
                "p90_ms": round(float(np.percentile(arr, 90)), 3),
            }

        out: Dict[str, Any] = {"system1": {}, "system2": {}}
        if self.enable_system1:
            self._update_expert_steps_if_needed(steps)
            for L in buckets:
                st = measure_trace(self._sys1_traces[L])
                out["system1"][f"c{self.cameras}_l{L}_s{self.suffix_rows}"] = st

            # Isolated stage breakdown on largest requested bucket (default 128) via temporary traces
            iso_L = max(buckets)
            b = self.buckets[iso_L]
            assert b.prefix_sys1 is not None and b.expert is not None
            t_vis = self._capture_trace(lambda: self._run_visions(iso_L))
            t_pfx = self._capture_trace(lambda: b.prefix_sys1.run(self.pre_kv, self.ctrl_buf, self.out_hidden))
            t_exp = self._capture_trace(lambda: b.expert.run(self.pre_kv, self.exp_mask, self.tables, self.noise, self.out))
            try:
                vis_m = measure_trace(t_vis)
                pfx_m = measure_trace(t_pfx)
                exp_m = measure_trace(t_exp)
            finally:
                for tid in (t_vis, t_pfx, t_exp):
                    ttnn.release_trace(self.device, tid)
            # Effective DRAM weight bytes read by System 1 (SigLIP x cameras_groups + 18L VLM + N*18L Expert)
            def _tbytes(t, bfp8: bool) -> float:
                return float(t.shape[-2] * t.shape[-1]) * (1088.0 / 1024.0 if bfp8 else 2.0)

            n_vis_groups = len(P.vision_groups(self.cameras))
            w_vis = n_vis_groups * (
                sum(_tbytes(t, True) for t in self.pe_tensors.ws)
                + _tbytes(self.pe_tensors.wpatch, False)
                + _tbytes(self.pe_tensors.wproj, True)
            )
            w_pfx = sum(_tbytes(t, True) for t in self.pe_tensors.wv[:-1]) + sum(
                _tbytes(t, False) for t in self.pe_tensors.wv16
            )
            w_exp_step = _tbytes(self._first_exp.w8[0], True) + _tbytes(self._first_exp.w16[0], False)
            w_exp = steps * w_exp_step
            tot_med = out["system1"][f"c{self.cameras}_l{iso_L}_s{self.suffix_rows}"]["median_ms"]
            out["system1"]["isolated_stages"] = {
                "bucket": iso_L,
                "num_steps": steps,
                "vision": vis_m,
                "prefix": pfx_m,
                "expert": exp_m,
                "expert_gbps": round((w_exp / 1e9) / (exp_m["median_ms"] / 1e3), 1),
                "total_weight_gb": round((w_vis + w_pfx + w_exp) / 1e9, 3),
                "effective_gbps": round(((w_vis + w_pfx + w_exp) / 1e9) / (tot_med / 1e3), 1),
            }

        if self.enable_system2 and self._sys2_decode_trace is not None and self.dec_tensors is not None:
            hl_L = min(buckets)
            p_hl = self.preset_by_bucket[hl_L]
            pre_m = measure_trace(self._sys2_prefill_traces[hl_L])

            # 18L-only decode (MODE_WRITE_HIDDEN, 1 step) vs 18L + full 257k lm_head (MODE_LOOP_LMHEAD, K steps)
            self._write_dec_ctrl(
                self.preprocessor.bos_token_id,
                0,
                self.cameras * 256 + 15,
                p_hl.pshape.ptv,
                self.cameras * 256 + 15,
                max_steps=1,
                mode=D.MODE_WRITE_HIDDEN,
            )
            dec18_m = measure_trace(self._sys2_decode_trace)

            self._write_dec_ctrl(
                self.preprocessor.bos_token_id,
                0,
                self.cameras * 256 + 15,
                p_hl.pshape.ptv,
                self.cameras * 256 + 15,
                max_steps=sys2_decode_tokens,
                mode=D.MODE_LOOP_LMHEAD,  # no EOS stop so exact K steps run!
            )
            dec_k_m = measure_trace(self._sys2_decode_trace, n_w=2, n_i=10)
            per_tok_ms = dec_k_m["median_ms"] / float(sys2_decode_tokens)

            w_18l_bytes = 18 * 8 * 840 * 16 * 1088
            w_lm_bytes = (
                self.dec_tensors.w_lm.shape[-2]
                * self.dec_tensors.w_lm.shape[-1]
                * (1088.0 / 1024.0 if self.lm_bfp8 else 2.0)
            )
            out["system2"] = {
                "prefill_bucket": hl_L,
                "prefill_vision_plus_18l": pre_m,
                "decode_18l_only_ms": dec18_m["median_ms"],
                "decode_18l_only_gbps": round((w_18l_bytes / 1e9) / (dec18_m["median_ms"] / 1e3), 1),
                "decode_tokens_bench": sys2_decode_tokens,
                "decode_with_257k_lm_head_total_ms": dec_k_m["median_ms"],
                "decode_with_257k_lm_head_ms_per_tok": round(per_tok_ms, 3),
                "decode_with_257k_lm_head_gbps": round(((w_18l_bytes + w_lm_bytes) / 1e9) / (per_tok_ms / 1e3), 1),
                "lm_head_dtype": "bfp8" if self.lm_bfp8 else "bf16",
                "lm_head_ms_per_tok": round(max(0.0, per_tok_ms - dec18_m["median_ms"]), 3),
                "lm_head_gb": round(w_lm_bytes / 1e9, 3),
                "bank_east_x": self.bcols.east_x,
            }

        return out

    def info(self) -> Dict[str, Any]:
        return {
            "model": "fineart-vla-p150",
            "policy_type": "fineart_vla",
            "weights_repo": self.weights_repo,
            "dispatch_profile": self.profile_name,
            "dispatch_mode": self.dispatch_mode,
            "worker_grid": f"{self.ncol}x{P.GRID_Y}",
            "bank_columns": list(self.bcols.cols),
            "bank_east_x": self.bcols.east_x,
            "num_cameras": self.cameras,
            "camera_keys": list(self.camera_keys),
            "action_horizon": self.horizon,
            "action_dim": self.preprocessor.action_dim,
            "suffix_bucket": self.suffix_rows,
            "prompt_buckets": [p.prompt_len for p in self.presets],
            "default_num_steps": self.default_num_steps,
            "enable_system1": self.enable_system1,
            "enable_system2": self.enable_system2,
            "lm_head_dtype": "bfp8" if self.lm_bfp8 else "bf16",
            "vocab_size": self.vocab_size,
            "kv_placement": "DRAM" if self.kv_dram else "L1",
            "stages": ("VISION", "PREFIX", "FINEART_EXPERT", "SUBTASK_DECODE"),
            "kernel_digest": self.kernel_digest,
            "compiled_presets": [p.name for p in self.presets],
        }

    def release_traces(self) -> None:
        import ttnn

        for d in (self._sys1_traces, self._sys2_full_traces, self._sys2_prefill_traces):
            for tid in d.values():
                try:
                    ttnn.release_trace(self.device, tid)
                except Exception:
                    pass
            d.clear()
        if self._sys2_decode_trace is not None:
            try:
                ttnn.release_trace(self.device, self._sys2_decode_trace)
            except Exception:
                pass
            self._sys2_decode_trace = None
        self._l1_at_capture = None

    def close(self) -> None:
        import ttnn

        if self._closed:
            return
        self.release_traces()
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
            raise RuntimeError("FineARTVLAMegakernel is closed")

    def __enter__(self) -> "FineARTVLAMegakernel":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
