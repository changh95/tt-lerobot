# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""``PI0FastMegakernel``: 3-stage persistent Blackhole megakernel with unified Metal trace replay.

Stages:
  1. ``VISION``      (``ttnn.generic_op``, 11x10/12x10): 27L SigLIP-SO400M + multimodal projector.
  2. ``PREFIX``      (``ttnn.generic_op``, 11x10/12x10): Language embed + full 18L PaliGemma-2B prefill
     + 1-row ``W_VFINAL`` -> 18 L1-resident bfp8 KV caches + ``out_hidden``.
  3. ``FAST_DECODE`` (``ttnn.generic_op``, 11x10/12x10): Zero-barrier 1-column-per-bank persistent multi-token
     18L Gemma-2B KV-cache decode + on-device bf16 HiFi4 FAST-vocab ``lm_head`` greedy argmax & early EOS exit.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    kernel_source_digest,
    resolve_dispatch_profile,
)

from . import dec_geometry as D
from . import dec_host as DH
from . import dec_program as DP
from . import pe_geometry as P
from . import pe_host as H
from . import pe_program as PP
from . import presets as PS


def all_kernel_sources() -> List[Path]:
    paths: List[Path] = []
    for d in (P.KDIR_PE, D.KDIR_DEC):
        for fn in sorted(os.listdir(d)):
            if fn.endswith((".cpp", ".hpp")):
                paths.append(Path(d) / fn)
    return paths


def pi0_fast_kernel_digest() -> str:
    return kernel_source_digest(all_kernel_sources())


@dataclass
class _PrefillBucket:
    preset: PS.PI0FastPreset
    visions: List[PP.PrefixEngineProgram]
    prefix: PP.PrefixEngineProgram


class PI0FastMegakernel:
    """Modular persistent Blackhole megakernel for ``pi0_fast`` (``lerobot/pi0fast-base`` / ``lerobot/pi0fast-libero``)."""

    def __init__(
        self,
        device,
        weights_repo_or_dir: str | Path,
        *,
        num_cameras: int = 2,
        dispatch: Optional[str] = None,
        bos_token_id: int = 2,
        stop_token_id: int = 235371,  # "|"
        fast_skip_tokens: int = 128,
        action_vocab_size: int = 2048,
        full_vocab_lm_head: bool = False,
        dec_mm_fidelity: int = 2,
        dec_att_fidelity: int = 2,
        prompt_buckets: Sequence[int] = PS.PROMPT_BUCKETS,
        weights: Optional[H.PI0FastWeights] = None,
    ):
        import ttnn

        self.device = device
        self.weights_repo = str(weights_repo_or_dir)
        self.num_cameras = int(num_cameras)
        self.profile_name, self.dispatch_mode, self.ncol = resolve_dispatch_profile(dispatch)
        self.bos_token_id = int(bos_token_id)
        self.stop_token_id = int(stop_token_id)
        self._closed = False
        self._prefill_traces: Dict[int, int] = {}
        self._full_traces: Dict[int, int] = {}
        self._decode_trace: Optional[int] = None
        self._last_vmask_key: Optional[Tuple[int, bytes]] = None
        self._last_tok_key: Optional[Tuple[int, bytes]] = None
        self._wall_clock_ticks_per_ms: float = 1_350_000.0  # auto-calibrated in warmup()
        self.kernel_digest = pi0_fast_kernel_digest()

        g = device.compute_with_storage_grid_size()
        if int(g.x) < self.ncol or int(g.y) < 10:
            raise RuntimeError(
                f"Device grid {g.x}x{g.y} < required {self.ncol}x10 for dispatch={self.dispatch_mode!r}"
            )

        self.presets = [
            PS.make_preset(self.num_cameras, int(L), dispatch=self.dispatch_mode) for L in sorted(prompt_buckets)
        ]
        self.preset_by_bucket: Dict[int, PS.PI0FastPreset] = {p.prompt_len: p for p in self.presets}
        self.alloc_ps = PS.alloc_pshape(self.presets)

        # Load folded weights once
        pp = weights if weights is not None else H.load_pi0_fast_weights(weights_repo_or_dir, fold=True)
        self.lm_head = DH.FastVocabLMHead(
            pp.lm_head,
            pp.final_g,
            fast_skip_tokens=fast_skip_tokens,
            action_vocab_size=action_vocab_size,
            full_vocab=full_vocab_lm_head,
        )

        # Allocate ALL persistent DRAM/L1 buffers BEFORE any trace capture
        self.registry = PersistentBufferRegistry()
        dram = ttnn.DRAM_MEMORY_CONFIG
        l1 = ttnn.L1_MEMORY_CONFIG

        max_cache_rows = max(p.cache_rows for p in self.presets)
        # Keep all 18 prefix KV caches L1-resident when cameras <= 2 (~78 KB/core!), else DRAM
        self.pre_kv_in_l1 = self.num_cameras <= 2
        kv_mem = l1 if self.pre_kv_in_l1 else dram
        self.pre_kv: List[Tuple] = [
            (
                self.registry.register(
                    f"pre_kv.k.{l}",
                    ttnn.zeros(
                        [1, 1, max_cache_rows, 256],
                        dtype=ttnn.bfloat8_b,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                        memory_config=kv_mem,
                    ),
                ),
                self.registry.register(
                    f"pre_kv.v.{l}",
                    ttnn.zeros(
                        [1, 1, max_cache_rows, 256],
                        dtype=ttnn.bfloat8_b,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                        memory_config=kv_mem,
                    ),
                ),
            )
            for l in range(P.V_L)
        ]
        self.ctrl_buf = self.registry.register(
            "ctrl",
            ttnn.from_torch(
                torch.zeros(1, 16, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.out_hidden = self.registry.register(
            "out_hidden",
            ttnn.from_torch(
                torch.zeros(1, 2048, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        self.bcols = D.discover_bank_columns(device)
        self.pe_tensors = PP.PrefixTensors(device, pp, self.alloc_ps, self.registry)
        self.dec_tensors = DP.DecodeTensors(
            device,
            pp,
            self.lm_head,
            self.registry,
            ncol=self.ncol,
            bcols=self.bcols,
            max_pos=max_cache_rows + PS.MAX_DECODE_STEPS + 64,
        )

        # Build Stage 1 (VISION) + Stage 2 (PREFIX) programs per prompt bucket
        self.buckets: Dict[int, _PrefillBucket] = {}
        for p in self.presets:
            visions = [
                PP.PrefixEngineProgram(
                    device,
                    self.pe_tensors,
                    p.pshape,
                    PP.VISION_OPS,
                    self.registry,
                    group=grp,
                    tag=f"vis_l{p.prompt_len}_g{gi}",
                )
                for gi, grp in enumerate(P.vision_groups(p.pshape.img))
            ]
            prefix = PP.PrefixEngineProgram(
                device,
                self.pe_tensors,
                p.pshape,
                PP.PREFIX_OPS,
                self.registry,
                tag=f"pfx_l{p.prompt_len}",
            )
            self.buckets[p.prompt_len] = _PrefillBucket(preset=p, visions=visions, prefix=prefix)

        # Build Stage 3 (FAST_DECODE) single-trace multi-token program
        self.decode_prog = DP.FastDecodeProgram(
            device,
            self.dec_tensors,
            ncol=self.ncol,
            mm_fidelity=dec_mm_fidelity,
            att_fidelity=dec_att_fidelity,
        )

        self._ctrl_host = torch.zeros(1, 16, dtype=torch.int32)
        self._tok_host = torch.zeros(1, self.alloc_ps.ntok, dtype=torch.int32)

    # ------------------------------------------------------------------ compilation & Metal trace capture
    def _run_prefill_ops(self, bucket: int) -> None:
        b = self.buckets[bucket]
        for v in b.visions:
            v.run(self.pre_kv, self.ctrl_buf, self.out_hidden)
        b.prefix.run(self.pre_kv, self.ctrl_buf, self.out_hidden)

    def _run_decode_op(self) -> None:
        self.decode_prog.run(
            self.pre_kv, self.pe_tensors.embed, self.pe_tensors.vmask, self.ctrl_buf, self.out_hidden
        )

    def _write_ctrl(
        self,
        token_id: int,
        step: int,
        cur_pos: int,
        ptv: int,
        bos_row: int,
        *,
        max_steps: int = 1,
        mode: int = D.MODE_WRITE_HIDDEN,
    ) -> None:
        import ttnn

        self._ctrl_host[0, 0] = int(token_id)
        self._ctrl_host[0, 1] = int(step)
        self._ctrl_host[0, 2] = int(cur_pos)
        self._ctrl_host[0, 3] = int(ptv)
        self._ctrl_host[0, 4] = int(bos_row)
        self._ctrl_host[0, 5] = int(max_steps)
        self._ctrl_host[0, 6] = int(mode)
        self._ctrl_host[0, 7] = int(self.stop_token_id)
        self._ctrl_host[0, 8] = int(self.lm_head.n_fast_vocab)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(self._ctrl_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self.ctrl_buf,
        )

    def warmup(self, prompt_buckets: Optional[Sequence[int]] = None) -> None:
        """Compile all programs eagerly, seal persistent buffer addresses, and capture Metal traces."""
        import ttnn

        self._check_open()
        buckets = sorted(self.buckets.keys()) if prompt_buckets is None else [int(x) for x in prompt_buckets]

        # 1. Eager compile pass for every bucket + decode BEFORE capturing any trace
        first_p = self.preset_by_bucket[buckets[0]]
        for L in buckets:
            p = self.preset_by_bucket[L]
            self._write_ctrl(
                self.bos_token_id,
                0,
                self.num_cameras * 256,
                p.pshape.ptv,
                self.num_cameras * 256,
                max_steps=1,
                mode=D.MODE_WRITE_HIDDEN,
            )
            if L not in self._prefill_traces:
                self._run_prefill_ops(L)
        if self._decode_trace is None:
            self._run_decode_op()
        ttnn.synchronize_device(self.device)

        # 2. Seal persistent buffer addresses
        self.registry.seal()

        # 3. Capture Metal traces (separate prefill + decode AND unified full VISION+PREFIX+DECODE per bucket!)
        for L in buckets:
            if L not in self._prefill_traces:
                tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                try:
                    self._run_prefill_ops(L)
                except BaseException:
                    ttnn.end_trace_capture(self.device, tid, cq_id=0)
                    ttnn.release_trace(self.device, tid)
                    raise
                ttnn.end_trace_capture(self.device, tid, cq_id=0)
                ttnn.synchronize_device(self.device)
                self._prefill_traces[L] = tid

            if L not in self._full_traces:
                tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                try:
                    self._run_prefill_ops(L)
                    self._run_decode_op()
                except BaseException:
                    ttnn.end_trace_capture(self.device, tid, cq_id=0)
                    ttnn.release_trace(self.device, tid)
                    raise
                ttnn.end_trace_capture(self.device, tid, cq_id=0)
                ttnn.synchronize_device(self.device)
                self._full_traces[L] = tid

        if self._decode_trace is None:
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            try:
                self._run_decode_op()
            except BaseException:
                ttnn.end_trace_capture(self.device, tid, cq_id=0)
                ttnn.release_trace(self.device, tid)
                raise
            ttnn.end_trace_capture(self.device, tid, cq_id=0)
            ttnn.synchronize_device(self.device)
            self._decode_trace = tid

        # 4. Calibrate on-device wall-clock tick rate once (for exact prefill vs decode breakdown in unified trace!)
        if not self.lm_head.full_vocab:
            self._write_ctrl(
                4022,
                0,
                self.num_cameras * 256,
                first_p.pshape.ptv,
                self.num_cameras * 256,
                max_steps=4,
                mode=D.MODE_LOOP_LMHEAD,
            )
            t0 = time.perf_counter()
            ttnn.execute_trace(self.device, self._decode_trace, cq_id=0, blocking=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            raw = ttnn.to_torch(self.dec_tensors.out_tokens).reshape(-1).to(torch.int64)
            ticks = int((int(raw[3]) - int(raw[1])) & 0xFFFFFFFF)
            if dt_ms > 1.0 and ticks > 100_000:
                self._wall_clock_ticks_per_ms = float(ticks) / dt_ms

    # ------------------------------------------------------------------ inference
    def select_bucket(self, n_tokens_with_bos: int, prompt_bucket: Optional[int] = None) -> int:
        if prompt_bucket is not None:
            L = int(prompt_bucket)
            if L not in self.preset_by_bucket:
                raise ValueError(f"prompt_bucket={L} not compiled (available: {sorted(self.preset_by_bucket)})")
            if n_tokens_with_bos > L:
                raise ValueError(f"prompt_bucket={L} cannot hold {n_tokens_with_bos} tokens (including BOS)")
            return L
        for p in self.presets:
            if p.prompt_len >= n_tokens_with_bos:
                return p.prompt_len
        raise ValueError(
            f"Prompt with BOS has {n_tokens_with_bos} tokens > max bucket {self.presets[-1].prompt_len}"
        )

    def _write_prefill_inputs(
        self,
        images: Union[torch.Tensor, Sequence[torch.Tensor]],
        lang_tokens: torch.Tensor,
        lang_masks: Optional[torch.Tensor],
        prompt_bucket: Optional[int],
        *,
        max_steps: int = 1,
        mode: int = D.MODE_WRITE_HIDDEN,
    ) -> Tuple[int, int, int]:
        """Prepare & upload per-request inputs into fixed-address DRAM buffers. Returns ``(bucket, ptv, bos_row)``."""
        import ttnn

        if isinstance(images, torch.Tensor) and images.ndim == 4:
            if images.shape[0] != self.num_cameras:
                raise ValueError(f"Expected {self.num_cameras} camera images, got {images.shape[0]}")
            pixels = images.to(torch.bfloat16) if images.dtype != torch.bfloat16 else images
        else:
            if len(images) != self.num_cameras:
                raise ValueError(f"Expected {self.num_cameras} camera images, got {len(images)}")
            pixels = torch.cat([torch.as_tensor(im).reshape(1, 3, 224, 224).to(torch.bfloat16) for im in images], dim=0)

        toks = torch.as_tensor(lang_tokens).reshape(-1).long()
        lmask = (toks != 0) if lang_masks is None else torch.as_tensor(lang_masks).reshape(-1).bool()
        n_valid = int(lmask.sum().item())
        if n_valid == 0 or not bool(lmask[:n_valid].all()):
            raise ValueError("lang_masks must mark a non-empty right-padded prompt")

        n_with_bos = n_valid + 1
        bucket = self.select_bucket(n_with_bos, prompt_bucket)
        preset = self.preset_by_bucket[bucket]
        ptv = preset.pshape.ptv
        bos_row = self.num_cameras * 256 + n_valid

        # 1. Images -> im2col [num_cameras * 256, 608] bf16
        im2col = H.im2col_patches(pixels).reshape(self.num_cameras * 256, P.S_KP * 32)
        if im2col.shape[0] < self.pe_tensors.im2col.shape[0]:
            im2col = torch.nn.functional.pad(im2col, (0, 0, 0, self.pe_tensors.im2col.shape[0] - im2col.shape[0]))
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(im2col, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            self.pe_tensors.im2col,
        )

        # 2. Token IDs [1, alloc_ntok] uint32 ROW_MAJOR (cached when unchanged)
        self._tok_host.zero_()
        self._tok_host[0, :n_valid] = toks[:n_valid].to(torch.int32)
        self._tok_host[0, n_valid] = self.bos_token_id
        tkey = (bucket, self._tok_host.numpy().tobytes())
        if tkey != self._last_tok_key:
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(self._tok_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
                self.pe_tensors.tokens,
            )
            self._last_tok_key = tkey

        # 3. Prefix validity key mask (cached when unchanged)
        valid = torch.zeros(ptv * 32, dtype=torch.bool)
        valid[: bos_row + 1] = True
        vkey = (bucket, valid.numpy().tobytes())
        if vkey != self._last_vmask_key:
            vmask = H.vlm_key_mask(valid, preset.pshape)
            pad_w = self.alloc_ps.ptv * 32 - vmask.shape[1]
            if pad_w > 0:
                vmask = torch.nn.functional.pad(vmask, (0, pad_w), value=H.MASK_NEG)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(vmask.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                self.pe_tensors.vmask,
            )
            self._last_vmask_key = vkey

        # 4. Control buffer (single H2D write drives BOTH PREFIX W_VFINAL and full multi-token FAST_DECODE!)
        self._write_ctrl(self.bos_token_id, 0, bos_row, ptv, bos_row, max_steps=max_steps, mode=mode)
        return bucket, ptv, bos_row

    def generate_tokens(
        self,
        images: Union[torch.Tensor, Sequence[torch.Tensor]],
        lang_tokens: torch.Tensor,
        lang_masks: Optional[torch.Tensor] = None,
        *,
        max_decoding_steps: int = 64,
        temperature: float = 0.0,
        prompt_bucket: Optional[int] = None,
        return_hiddens: bool = False,
    ) -> Tuple[List[int], Dict[str, Any]]:
        """Run Stage 1 (VISION) + Stage 2 (PREFIX) + Stage 3 (FAST_DECODE) until ``|`` or ``max_decoding_steps``."""
        import ttnn

        self._check_open()
        if max_decoding_steps > PS.MAX_DECODE_STEPS:
            raise ValueError(f"max_decoding_steps={max_decoding_steps} > compiled max {PS.MAX_DECODE_STEPS}")

        use_on_device_loop = (
            temperature == 0.0 and not return_hiddens and not self.lm_head.full_vocab
        )
        mode = (
            (D.MODE_INIT_LMHEAD | D.MODE_LOOP_LMHEAD | D.MODE_STOP_ON_EOS)
            if use_on_device_loop
            else D.MODE_WRITE_HIDDEN
        )

        t_total0 = time.perf_counter()
        bucket, ptv, bos_row = self._write_prefill_inputs(
            images, lang_tokens, lang_masks, prompt_bucket, max_steps=max_decoding_steps, mode=mode
        )

        if bucket not in self._full_traces or self._decode_trace is None:
            self.warmup([bucket])
            # Re-write ctrl since warmup ran calibration
            self._write_ctrl(self.bos_token_id, 0, bos_row, ptv, bos_row, max_steps=max_decoding_steps, mode=mode)

        self.registry.verify()

        if use_on_device_loop:
            # --- UNIFIED 1-TRACE EXECUTION: VISION + PREFIX + ALL AUTOREGRESSIVE DECODE STEPS + ARGMAX ---
            t_dev0 = time.perf_counter()
            ttnn.execute_trace(self.device, self._full_traces[bucket], cq_id=0, blocking=True)
            raw = ttnn.to_torch(self.dec_tensors.out_tokens).reshape(-1).to(torch.int64)
            t_dev_ms = (time.perf_counter() - t_dev0) * 1000.0
            t_total_ms = (time.perf_counter() - t_total0) * 1000.0

            n_gen = int(raw[0].item())
            n_gen = max(1, min(n_gen, int(max_decoding_steps)))
            generated = [int(raw[4 + i].item()) for i in range(n_gen)]
            n_dec = max(0, n_gen - 1)
            ticks_dec = int((int(raw[3].item()) - int(raw[2].item())) & 0xFFFFFFFF)
            t_dec_ms = float(ticks_dec) / self._wall_clock_ticks_per_ms if n_dec > 0 else 0.0
            t_dec_ms = min(t_dec_ms, t_dev_ms)
            t_pre_ms = max(0.0, t_dev_ms - t_dec_ms)
            per_tok_ms = (t_dec_ms / n_dec) if n_dec > 0 else 0.0

            info: Dict[str, Any] = {
                "prompt_bucket": bucket,
                "ptv": ptv,
                "bos_row": bos_row,
                "n_tokens": len(generated),
                "n_decode_steps": n_dec,
                "prefill_ms": round(t_pre_ms, 3),
                "decode_ms": round(t_dec_ms, 3),
                "per_token_ms": round(per_tok_ms, 3),
                "total_ms": round(t_total_ms, 3),
                "device_ms": round(t_dev_ms, 3),
            }
            return generated, info

        # --- Fallback host-driven loop (temperature > 0, return_hiddens=True, or full 257K vocab) ---
        t_pre0 = time.perf_counter()
        ttnn.execute_trace(self.device, self._prefill_traces[bucket], cq_id=0, blocking=True)
        h0 = ttnn.to_torch(self.out_hidden).float().reshape(2048)
        tok = self.lm_head.project_argmax(h0, temperature=temperature)
        t_pre_ms = (time.perf_counter() - t_pre0) * 1000.0

        generated = [tok]
        hiddens: List[torch.Tensor] = [h0] if return_hiddens else []
        step_lats_ms: List[float] = []

        t_dec0 = time.perf_counter()
        if not (temperature == 0.0 and tok == self.stop_token_id):
            for step in range(max_decoding_steps - 1):
                t_s0 = time.perf_counter()
                cur_pos = bos_row + 1 + step
                self._write_ctrl(tok, step, cur_pos, ptv, bos_row, max_steps=1, mode=D.MODE_WRITE_HIDDEN)
                ttnn.execute_trace(self.device, self._decode_trace, cq_id=0, blocking=True)
                hs = ttnn.to_torch(self.out_hidden).float().reshape(2048)
                tok = self.lm_head.project_argmax(hs, temperature=temperature)
                step_lats_ms.append((time.perf_counter() - t_s0) * 1000.0)
                generated.append(tok)
                if return_hiddens:
                    hiddens.append(hs)
                if temperature == 0.0 and tok == self.stop_token_id:
                    break
        t_dec_ms = (time.perf_counter() - t_dec0) * 1000.0
        t_total_ms = (time.perf_counter() - t_total0) * 1000.0

        info = {
            "prompt_bucket": bucket,
            "ptv": ptv,
            "bos_row": bos_row,
            "n_tokens": len(generated),
            "n_decode_steps": len(step_lats_ms),
            "prefill_ms": round(t_pre_ms, 3),
            "decode_ms": round(t_dec_ms, 3),
            "per_token_ms": round(float(sum(step_lats_ms) / max(1, len(step_lats_ms))), 3),
            "total_ms": round(t_total_ms, 3),
            "device_ms": round(t_pre_ms + t_dec_ms, 3),
        }
        if return_hiddens:
            info["hiddens"] = hiddens
        return generated, info

    # ------------------------------------------------------------------ lifecycle
    def release_traces(self) -> None:
        import ttnn

        for d in (self._prefill_traces, self._full_traces):
            for tid in d.values():
                try:
                    ttnn.release_trace(self.device, tid)
                except Exception:
                    pass
            d.clear()
        if self._decode_trace is not None:
            try:
                ttnn.release_trace(self.device, self._decode_trace)
            except Exception:
                pass
            self._decode_trace = None

    def close(self) -> None:
        if self._closed:
            return
        self.release_traces()
        self.registry.deallocate_all()
        self._closed = True

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("PI0FastMegakernel is closed")

    def __enter__(self) -> "PI0FastMegakernel":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
