# SPDX-License-Identifier: Apache-2.0
"""Unified 4-stage 100% persistent ``bfloat8_b`` Blackhole megakernel pipeline for NVIDIA GR00T-N1.7-3B (DROID).

Pipeline captured into **ONE unified Metal trace** over fixed-address sealed buffers:
  1. ``GR00T_VISION``  (`VisionMK`):  24L Qwen3-VL-2B ViT + 3 DeepStack + Final Merger (`[1792, 768] -> 4x [448, 2048]`)
  2. ``GR00T_PREFIX``  (`PrefixMK`):  16L Qwen3-VL-2B LM (`S_pad=512`, interleaved mRoPE, DeepStack adds, no final norm)
  3. ``GR00T_ADAPTER`` (`AdapterMK`): `vlln` + 4L VL Self-Attention (`32x64`, `FF 8192`) + 16x Cross-Attn K/V Hoist
  4. ``GR00T_DIT``     (`DiTMK`):     StateEnc + 32L AlternateVLDiT x `num_steps=1..16` + ActionEnc/Dec/Euler

Strict zero-UMD invariant: importing this module never imports ``ttnn`` or opens any Tenstorrent device.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import torch

from tt_lerobot.megakernel.common import (
    MEGAKERNEL_WORKER_L1_SIZE,
    PersistentBufferRegistry,
    open_megakernel_device,
    resolve_dispatch_profile,
)

from .config import (
    ACTION_DIM_PAD,
    ACTION_HORIZON,
    CROSS_TXT_PAD,
    DEFAULT_EMBODIMENT,
    DEFAULT_NUM_STEPS,
    DEFAULT_SEED,
    DEFAULT_WEIGHTS_REPO,
    DEFAULT_WEIGHTS_REVISION,
    DIT_M_PAD,
    MAX_ACTION_DIM,
    S_PAD,
    STATE_DIM_PAD,
    STEP_RANGE,
    TILE,
    TOTAL_IMAGE_TOKENS,
    TOTAL_PATCHES,
    GR00TN17CompiledPreset,
    GR00TN17Output,
    GR00TN17RuntimeRequest,
    get_layout_spec,
    groot_n17_kernel_digest,
    groot_n17_libero_kernel_digest,
    preset_metadata_dict,
)
from .mk_adapter import AdapterMK
from .mk_adapter import arena as adapter_arena
from .mk_adapter import geometry as adapter_geo
from .mk_dit import DiTMK
from .mk_dit import arena as dit_arena
from .mk_prefix import PrefixMK
from .mk_prefix import arena as prefix_arena
from .mk_vision import VisionMK
from .mk_vision import arena as vision_arena
from .preprocess import (
    FormattedPrompt,
    GR00TN17Formatter,
    GR00TTokenizer,
    build_droid_norm_spec,
    build_libero_norm_spec,
)
from .weights import GR00TN17Weights, load_groot_n17_weights, resolve_tokenizer_path


class GR00TN17Megakernel:
    """100% persistent ``bfloat8_b`` Blackhole megakernel policy for ``nvidia/GR00T-N1.7-3B`` (DROID)."""

    def __init__(
        self,
        device: Any,
        weights: GR00TN17Weights,
        tokenizer: GR00TTokenizer,
        *,
        preset: Optional[GR00TN17CompiledPreset] = None,
        num_steps: int = DEFAULT_NUM_STEPS,
        owns_device: bool = False,
        capture_trace: bool = True,
    ) -> None:
        import ttnn

        t_init0 = time.perf_counter()
        self.device = device
        self._owns_device = bool(owns_device)
        self.weights = weights
        self.timings: Dict[str, float] = {}

        g = device.compute_with_storage_grid_size()
        gx, gy = int(g.x), int(g.y)
        if preset is None:
            preset = GR00TN17CompiledPreset(
                grid_x=gx,
                grid_y=gy,
                layout=weights.layout,
                embodiment=weights.embodiment,
                embodiment_id=weights.embodiment_id,
            )
        if (gx, gy) != (preset.grid_x, preset.grid_y):
            raise ValueError(f"Device grid {gx}x{gy} != preset {preset.grid_x}x{preset.grid_y}")
        self.preset = preset
        self.layout_spec = get_layout_spec(preset.layout)
        self.runtime = GR00TN17RuntimeRequest(num_steps=int(num_steps))

        # Host formatter (DROID or LIBERO-Sim)
        if weights.is_lerobot:
            self.norm_spec = build_libero_norm_spec(weights)
        else:
            self.norm_spec = build_droid_norm_spec(
                weights.processor_kwargs, weights.statistics, weights.embodiment, weights.embodiment_id
            )
        embed_table = weights.get("backbone.model.model.language_model.embed_tokens.weight", torch.bfloat16)
        self.formatter = GR00TN17Formatter(tokenizer, embed_table, self.norm_spec, layout_spec=self.layout_spec)

        fid_str = {0: "LoFi", 2: "HiFi2", 3: "HiFi3", 4: "HiFi4"}
        mm_fid = fid_str[preset.mm_fidelity]
        mlp_fid = fid_str[preset.mlp_fidelity]

        # Build all 4 persistent stages on device
        self.registry = PersistentBufferRegistry()
        rd = weights.reader()

        vw = vision_arena.fold_vision(rd, layout_spec=self.layout_spec)
        self.vision = VisionMK(
            device, vw, layout=self.layout_spec.layout, fidelity=mlp_fid, mlp_fidelity=mlp_fid, timings=self.timings
        )
        del vw

        llm_layers = prefix_arena.extract_llm_layers(rd)
        self.prefix = PrefixMK(
            device, llm_layers, layout_spec=self.layout_spec, fidelity=mlp_fid, mlp_fidelity=mlp_fid, timings=self.timings
        )
        del llm_layers

        aw = adapter_arena.extract_adapter_weights(rd)
        self.adapter = AdapterMK(
            device, aw, layout_spec=self.layout_spec, fidelity=mlp_fid, mlp_fidelity=mlp_fid, timings=self.timings
        )
        del aw

        dit_host = dit_arena.DiTWeightsHost(rd, lambda k: weights.slot(k))
        self.dit = DiTMK(
            device,
            dit_host,
            layout_spec=self.layout_spec,
            num_steps=int(num_steps),
            fidelity=mm_fid,
            mlp_fidelity=mlp_fid,
            timings=self.timings,
        )

        for stage_name, stg in (
            ("vision", self.vision),
            ("prefix", self.prefix),
            ("adapter", self.adapter),
            ("dit", self.dit),
        ):
            for idx, buf in enumerate(stg.persistent()):
                self.registry.register(f"{stage_name}/p{idx}", buf)

        # Allocate ALL shared fixed-address input / mid / output DRAM buffers BEFORE sealing!
        dram = ttnn.DRAM_MEMORY_CONFIG
        ls = self.layout_spec

        def alloc(name: str, shape: Tuple[int, ...], dtype) -> Any:
            t = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dtype, ttnn.TILE_LAYOUT, device, dram)
            return self.registry.register(name, t)

        # Request inputs
        self.buf_pix = alloc("in/pix", (1, 1, ls.total_patches, 768), ttnn.bfloat16)
        self.buf_text = alloc("in/text", (1, 1, S_PAD, 2048), ttnn.bfloat16)
        self.buf_rope = alloc("in/rope", (1, 1, S_PAD, 256), ttnn.float32)
        self.buf_vl_mask = alloc("in/vl_mask", (1, 1, TILE, S_PAD), ttnn.bfloat16)
        self.buf_ct_mask = alloc("in/ct_mask", (1, 1, DIT_M_PAD, CROSS_TXT_PAD), ttnn.bfloat16)
        self.buf_state = alloc("in/state", (1, 1, TILE, STATE_DIM_PAD), ttnn.bfloat16)
        self.buf_noise = alloc("in/noise", (1, 1, DIT_M_PAD, ACTION_DIM_PAD), ttnn.float32)

        # Shared inter-stage on-device buffers (zero host round-trip!)
        self.buf_img = alloc("mid/img", (1, 1, ls.total_image_tokens, 2048), ttnn.bfloat16)
        self.buf_deep = [alloc(f"mid/deep{i}", (1, 1, ls.total_image_tokens, 2048), ttnn.bfloat16) for i in range(3)]
        self.buf_llm = alloc("mid/llm", (1, 1, S_PAD, 2048), ttnn.bfloat16)
        self.buf_vl = alloc("mid/vl", (1, 1, S_PAD, 2048), ttnn.bfloat16)
        self.buf_kv_img = alloc(
            "mid/kv_img", (1, 1, adapter_geo.N_IMG_CROSS * ls.kv_img_blk_tiles * TILE, TILE), ttnn.bfloat8_b
        )
        self.buf_kv_txt = alloc(
            "mid/kv_txt", (1, 1, adapter_geo.N_TXT_CROSS * adapter_geo.KV_TXT_BLK_T * TILE, TILE), ttnn.bfloat8_b
        )

        # Output
        self.buf_out = alloc("out/actions", (1, 1, DIT_M_PAD, ACTION_DIM_PAD), ttnn.float32)

        # Seed inputs with valid finite defaults so warm-up & trace capture are clean
        self._last_prompt_key: Optional[str] = None
        self._trace_id: Optional[int] = None

        # Seal persistent buffer registry BEFORE any Metal trace capture!
        self.registry.seal()
        self.timings["total_init_s"] = time.perf_counter() - t_init0

        if capture_trace:
            self._seed_defaults()
            self.capture_unified_trace()

    @classmethod
    def from_pretrained(
        cls,
        weights: str | Path = DEFAULT_WEIGHTS_REPO,
        *,
        revision: Optional[str] = None,
        embodiment: Optional[str] = None,
        tokenizer_dir: Optional[str | Path] = None,
        device: Any = None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        num_steps: int = DEFAULT_NUM_STEPS,
        mm_fidelity: int = 2,
        mlp_fidelity: Optional[int] = None,
        capture_trace: bool = True,
    ) -> "GR00TN17Megakernel":
        w = load_groot_n17_weights(weights, revision=revision, embodiment=embodiment)
        if mlp_fidelity is None:
            mlp_fidelity = 2 if w.layout == "libero_sim" else 0
        tok = GR00TTokenizer(resolve_tokenizer_path(tokenizer_dir))
        owns_dev = device is None
        if device is None:
            device = open_megakernel_device(device_id=device_id, dispatch=dispatch)
        g = device.compute_with_storage_grid_size()
        preset = GR00TN17CompiledPreset(
            grid_x=int(g.x),
            grid_y=int(g.y),
            layout=w.layout,
            embodiment=w.embodiment,
            embodiment_id=w.embodiment_id,
            mm_fidelity=int(mm_fidelity),
            mlp_fidelity=int(mlp_fidelity),
            att_fidelity=int(mm_fidelity),
        )
        return cls(
            device,
            w,
            tok,
            preset=preset,
            num_steps=num_steps,
            owns_device=owns_dev,
            capture_trace=capture_trace,
        )

    def _seed_defaults(self) -> None:
        import ttnn

        fp = self.formatter.format_prompt("pick up the object")
        self._upload_prompt(fp)
        pix0 = torch.zeros(1, 1, self.layout_spec.total_patches, 768, dtype=torch.bfloat16)
        st0 = torch.zeros(1, 1, TILE, STATE_DIM_PAD, dtype=torch.bfloat16)
        nz0 = torch.zeros(1, 1, DIT_M_PAD, ACTION_DIM_PAD, dtype=torch.float32)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(pix0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.buf_pix)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(st0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.buf_state)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(nz0, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), self.buf_noise)
        ttnn.synchronize_device(self.device)

    def _run_all_stages_untraced(self) -> None:
        self.vision.run(self.buf_pix, self.buf_img, self.buf_deep)
        self.prefix.run(self.buf_text, self.buf_rope, self.buf_img, self.buf_deep, self.buf_llm)
        self.adapter.run(self.buf_llm, self.buf_vl_mask, self.buf_vl, self.buf_kv_img, self.buf_kv_txt)
        self.dit.run(self.buf_state, self.buf_noise, self.buf_ct_mask, self.buf_kv_img, self.buf_kv_txt, self.buf_out)

    def capture_unified_trace(self) -> int:
        """Compile all 4 stages once and capture ONE unified Metal trace over all 4 persistent programs."""
        import ttnn

        self.registry.verify()
        if self._trace_id is not None:
            ttnn.release_trace(self.device, self._trace_id)
            self._trace_id = None
        t0 = time.perf_counter()
        # 1. Warm compile + program cache populate
        self._run_all_stages_untraced()
        ttnn.synchronize_device(self.device)
        t1 = time.perf_counter()
        # 2. Capture unified Metal trace over all 4 stages!
        tid = ttnn.begin_trace_capture(self.device, cq_id=0)
        self._run_all_stages_untraced()
        ttnn.end_trace_capture(self.device, tid, cq_id=0)
        ttnn.synchronize_device(self.device)
        self._trace_id = tid
        self.timings["compile_warmup_s"] = t1 - t0
        self.timings["trace_capture_s"] = time.perf_counter() - t1
        return tid

    def reconfigure_runtime_steps(self, num_steps: int) -> None:
        """Update runtime denoising steps ``N in 1..16`` via 64B ``ctrl_buf`` + compact AdaLN (ZERO trace recapture!)."""
        import ttnn

        lo, hi = STEP_RANGE
        n = int(num_steps)
        if not (lo <= n <= hi):
            raise ValueError(f"num_steps={n} outside supported runtime range [{lo}, {hi}]")
        if n == self.runtime.num_steps:
            return
        self.dit.upload_step_schedule(n)
        ttnn.synchronize_device(self.device)
        self.runtime.num_steps = n
        self.registry.verify()

    def _upload_prompt(self, fp: FormattedPrompt) -> bool:
        """Upload prompt tensors only when instruction changes (cached pre-tilized host tensors!)."""
        import ttnn

        if self._last_prompt_key == fp.key:
            return False
        if fp.host_cache is None:
            fp.host_cache = {
                "text": ttnn.from_torch(
                    fp.text_rows.reshape(1, 1, S_PAD, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
                ),
                "rope": ttnn.from_torch(
                    fp.rope.reshape(1, 1, S_PAD, 256), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT
                ),
                "vl_mask": ttnn.from_torch(fp.vl_mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                "ct_mask": ttnn.from_torch(fp.cross_txt_mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            }
        hc = fp.host_cache
        ttnn.copy_host_to_device_tensor(hc["text"], self.buf_text)
        ttnn.copy_host_to_device_tensor(hc["rope"], self.buf_rope)
        ttnn.copy_host_to_device_tensor(hc["vl_mask"], self.buf_vl_mask)
        ttnn.copy_host_to_device_tensor(hc["ct_mask"], self.buf_ct_mask)
        self._last_prompt_key = fp.key
        return True

    def replay_unified_trace(self) -> float:
        """Execute the sealed 4-stage unified Metal trace once and return wall device latency in ms."""
        import ttnn

        if self._trace_id is None:
            self.capture_unified_trace()
        self.registry.verify()
        t0 = time.perf_counter()
        ttnn.execute_trace(self.device, self._trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(self.device)
        return (time.perf_counter() - t0) * 1000.0

    def predict(
        self,
        images: Mapping[str, np.ndarray],
        state: Mapping[str, Any],
        instruction: str,
        *,
        noise: Optional[torch.Tensor] = None,
        seed: Optional[int] = DEFAULT_SEED,
        num_steps: Optional[int] = None,
    ) -> GR00TN17Output:
        """Full end-to-end prediction: preprocess -> upload -> ONE unified Metal trace replay -> decode."""
        import ttnn

        t_start = time.perf_counter()
        if num_steps is not None and int(num_steps) != self.runtime.num_steps:
            self.reconfigure_runtime_steps(int(num_steps))

        # 1. Host preprocess (composed separable 1D resize + LRU prompt cache + state norm + noise)
        pix_t = self.formatter.format_images(images)
        fp = self.formatter.format_prompt(instruction)
        st_t = self.formatter.format_state(state)
        nz_t = self.formatter.format_noise(noise=noise, seed=seed)
        t_pre = time.perf_counter()

        # 2. Fixed-address H2D upload (prompt skipped on cache hit!; in-order on cq_id=0 with execute_trace)
        prompt_uploaded = self._upload_prompt(fp)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(pix_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.buf_pix)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(st_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.buf_state)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(nz_t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), self.buf_noise)
        t_up = time.perf_counter()

        # 3. ONE unified Metal trace replay across all 4 stages!
        if self._trace_id is None:
            self.capture_unified_trace()
        self.registry.verify()
        ttnn.execute_trace(self.device, self._trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(self.device)
        t_dev = time.perf_counter()

        # 4. Single tiny D2H readback (40 KB fp32) + vectorized SE(3) physical decode
        out_full = ttnn.to_torch(self.buf_out).reshape(DIT_M_PAD, ACTION_DIM_PAD)
        pred_norm = out_full[1 : 1 + ACTION_HORIZON, :MAX_ACTION_DIM].to(torch.float32).unsqueeze(0).contiguous()
        acts = self.formatter.decode_actions(pred_norm, state)
        t_end = time.perf_counter()

        pre_ms = (t_pre - t_start) * 1000.0
        up_ms = (t_up - t_pre) * 1000.0
        dev_ms = (t_dev - t_up) * 1000.0
        post_ms = (t_end - t_dev) * 1000.0
        tot_ms = (t_end - t_start) * 1000.0

        return GR00TN17Output(
            actions=acts,
            action_pred_normalized=pred_norm.numpy(),
            seq_len=fp.seq_len,
            prompt_tokens=fp.prompt_tokens,
            num_steps=self.runtime.num_steps,
            seed=None if noise is not None else (DEFAULT_SEED if seed is None else int(seed)),
            preprocess_ms=pre_ms,
            upload_ms=up_ms,
            device_ms=dev_ms,
            readback_post_ms=post_ms,
            total_ms=tot_ms,
            timing_ms={
                "preprocess_ms": round(pre_ms, 3),
                "upload_ms": round(up_ms, 3),
                "device_ms": round(dev_ms, 3),
                "readback_post_ms": round(post_ms, 3),
                "total_ms": round(tot_ms, 3),
                "prompt_uploaded": prompt_uploaded,
            },
        )

    def benchmark_stages(self, iters: int = 10, warmup: int = 3) -> Dict[str, Dict[str, float]]:
        """Measure isolated per-stage Metal trace latencies AND unified 4-stage trace replay latency."""
        import ttnn

        def bench_fn(fn) -> Dict[str, float]:
            fn()
            ttnn.synchronize_device(self.device)
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            fn()
            ttnn.end_trace_capture(self.device, tid, cq_id=0)
            ttnn.synchronize_device(self.device)
            try:
                for _ in range(warmup):
                    ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(self.device)
                times = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(self.device)
                    times.append((time.perf_counter() - t0) * 1000.0)
            finally:
                ttnn.release_trace(self.device, tid)
            arr = np.asarray(times, dtype=np.float64)
            return {
                "median_ms": round(float(np.median(arr)), 3),
                "min_ms": round(float(arr.min()), 3),
                "mean_ms": round(float(arr.mean()), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
            }

        # Temporarily release unified trace to keep trace region clean, then recapture after stage benches
        had_unified = self._trace_id is not None
        if self._trace_id is not None:
            ttnn.release_trace(self.device, self._trace_id)
            self._trace_id = None

        out = {
            "vision": bench_fn(lambda: self.vision.run(self.buf_pix, self.buf_img, self.buf_deep)),
            "prefix": bench_fn(lambda: self.prefix.run(self.buf_text, self.buf_rope, self.buf_img, self.buf_deep, self.buf_llm)),
            "adapter": bench_fn(lambda: self.adapter.run(self.buf_llm, self.buf_vl_mask, self.buf_vl, self.buf_kv_img, self.buf_kv_txt)),
            "dit": bench_fn(lambda: self.dit.run(self.buf_state, self.buf_noise, self.buf_ct_mask, self.buf_kv_img, self.buf_kv_txt, self.buf_out)),
        }
        out["sum_stages_ms"] = {
            "median_ms": round(sum(out[k]["median_ms"] for k in ("vision", "prefix", "adapter", "dit")), 3)
        }
        if had_unified:
            self.capture_unified_trace()
            for _ in range(warmup):
                self.replay_unified_trace()
            utimes = [self.replay_unified_trace() for _ in range(iters)]
            uarr = np.asarray(utimes, dtype=np.float64)
            out["unified_trace"] = {
                "median_ms": round(float(np.median(uarr)), 3),
                "min_ms": round(float(uarr.min()), 3),
                "mean_ms": round(float(uarr.mean()), 3),
                "p95_ms": round(float(np.percentile(uarr, 95)), 3),
            }
        # Effective DRAM bandwidths (GB/s)
        out["bandwidth_gb_s"] = {
            "vision": round(self.vision.arena_bytes / (out["vision"]["median_ms"] * 1e6), 1),
            "prefix": round(self.prefix.arena_bytes / (out["prefix"]["median_ms"] * 1e6), 1),
            "adapter": round(self.adapter.arena_bytes / (out["adapter"]["median_ms"] * 1e6), 1),
            "dit": round(
                (self.dit.arena_bytes_per_step * self.runtime.num_steps) / (out["dit"]["median_ms"] * 1e6), 1
            ),
        }
        return out

    def info(self) -> Dict[str, Any]:
        return {
            "model": "NVIDIA Isaac GR00T-N1.7-3B (100% Persistent bfp8 Blackhole Megakernel)",
            "architecture": "4-stage unified Metal trace (GR00T_VISION -> GR00T_PREFIX -> GR00T_ADAPTER -> GR00T_DIT)",
            "worker_l1_size": MEGAKERNEL_WORKER_L1_SIZE,
            "metadata": preset_metadata_dict(self.preset, self.runtime),
            "arena_mb": {
                "vision": round(self.vision.arena_bytes / 1e6, 2),
                "prefix": round(self.prefix.arena_bytes / 1e6, 2),
                "adapter": round(self.adapter.arena_bytes / 1e6, 2),
                "dit_per_step": round(self.dit.arena_bytes_per_step / 1e6, 2),
                "dit_total_for_steps": round((self.dit.arena_bytes_per_step * self.runtime.num_steps) / 1e6, 2),
            },
            "kernel_digest": (
                groot_n17_kernel_digest()
                if self.layout_spec.layout == "droid"
                else groot_n17_libero_kernel_digest()
            ),
            "init_timings_s": {k: round(float(v), 3) for k, v in self.timings.items()},
        }

    def close(self) -> None:
        import ttnn

        if self._trace_id is not None:
            try:
                ttnn.release_trace(self.device, self._trace_id)
            except Exception:
                pass
            self._trace_id = None
        self.registry.deallocate_all()
        if self._owns_device and self.device is not None:
            ttnn.close_device(self.device)
            self.device = None
