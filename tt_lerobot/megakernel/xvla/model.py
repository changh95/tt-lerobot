"""``XVLAMegakernel``: 100% on-device 3-stage persistent Blackhole megakernel with sealed buffers & 1-trace replay.

Pipeline captured in ONE Metal trace per prompt bucket:
  1. ``XVLA_VISION``      (persistent ``ttnn.generic_op``): 4-stage Florence-2 DaViT + MultiModalProjector
  2. ``XVLA_PREFIX``      (persistent ``ttnn.generic_op``): 12L Post-LN BART Encoder + fused vlm_proj / aux_visual_proj -> x_ctx
  3. ``XVLA_ACTION_LOOP`` (persistent ``ttnn.generic_op``): 24L Pre-LN SoftPromptedTransformer x runtime N Euler steps
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    TILE,
    kernel_source_digest,
    open_megakernel_device,
    resolve_dispatch_profile,
)
from . import config as C
from .action_program import XA_KERNELS, XVLAActionProgram, XVLAActionWeightsOnDevice
from .prefix_program import (
    XP_KERNELS,
    XVLAPrefixProgram,
    XVLAPrefixWeightsOnDevice,
    build_spt_pos_dynamic_tensor,
    build_text_plus_pos_tensor,
    build_x_ctx_constant_tail,
)
from .vision_program import XV_KERNELS, XVLAVisionProgram, XVLAVisionWeightsOnDevice
from .weights import XVLAFoldedWeights, load_xvla_weights

KDIR = Path(__file__).resolve().parent / "kernels"


def xvla_kernel_digest() -> str:
    """16-hex SHA256 digest over all X-VLA C++ megakernel sources."""
    srcs = sorted(p for p in KDIR.iterdir() if p.suffix in (".cpp", ".hpp"))
    return kernel_source_digest(srcs)


@dataclass
class XVLAPrediction:
    actions_7d: np.ndarray   # [30, 7] float32 absolute LIBERO actions [x,y,z, ax,ay,az, grip]
    actions_20d: np.ndarray  # [30, 20] float32 raw EE6D actions (with final sigmoid on cols 9, 19)
    prompt_bucket: int
    num_steps: int
    domain_id: int
    device_ms: float
    upload_ms: float
    preprocess_ms: float
    postprocess_ms: float
    total_ms: float


class XVLAMegakernel:
    """Modular persistent Blackhole megakernel host for X-VLA (``lerobot/xvla-libero``)."""

    def __init__(
        self,
        device,
        weights: XVLAFoldedWeights,
        *,
        num_cameras: Optional[int] = None,
        num_views: Optional[int] = None,
        prompt_buckets: Sequence[int] = (50,),
        num_steps: int = 10,
        domain_id: Optional[int] = None,
        mm_fidelity: Optional[int] = None,
        att_fidelity: Optional[int] = None,
        dispatch: Optional[str] = None,
        flip_wrist_180: bool = True,
        warmup: bool = True,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
        self.profile_name, self.dispatch_mode, self.grid_x = resolve_dispatch_profile(dispatch)
        self.grid_y = 10
        self.num_cameras = int(weights.num_cameras if num_cameras is None else num_cameras)
        self.num_views = int(weights.num_views if num_views is None else num_views)
        self.prompt_buckets = tuple(sorted(int(b) for b in prompt_buckets))
        for b in self.prompt_buckets:
            if b not in C.SUPPORTED_PROMPT_BUCKETS:
                raise ValueError(f"Unsupported prompt_bucket={b} (expected in {C.SUPPORTED_PROMPT_BUCKETS})")
        if not 1 <= int(num_steps) <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={num_steps} outside 1..{C.MAX_NUM_STEPS}")
        self.num_steps = int(num_steps)
        self.domain_id = int(weights.default_domain_id if domain_id is None else domain_id)
        self.flip_wrist_180 = bool(flip_wrist_180)

        env_mf = os.environ.get("XVLA_MM_FID")
        env_af = os.environ.get("XVLA_ATT_FID")
        self.mm_fidelity = int(mm_fidelity if mm_fidelity is not None else (env_mf if env_mf else 2))
        self.att_fidelity = int(att_fidelity if att_fidelity is not None else (env_af if env_af else 2))

        self.kernel_digest = xvla_kernel_digest()
        self.tokenizer = C.XVLATokenizerHelper()
        self.tokenizer._ensure()  # preload BART tokenizer once at init (eliminates 1.4s cold first call!)

        self.presets: Dict[int, C.XVLACompiledPreset] = {
            b: C.make_preset(
                num_cameras=self.num_cameras,
                num_views=self.num_views,
                prompt_bucket=b,
                grid_x=self.grid_x,
                grid_y=self.grid_y,
                mm_fidelity=self.mm_fidelity,
                att_fidelity=self.att_fidelity,
            )
            for b in self.prompt_buckets
        }

        # Allocate EVERY persistent buffer across ALL buckets BEFORE sealing & capturing any Metal trace!
        self.registry = PersistentBufferRegistry()
        self.vision_shared = XVLAVisionWeightsOnDevice(
            device, weights, self.registry, num_cameras=self.num_cameras, ncol=self.grid_x
        )
        self.vision_prog = XVLAVisionProgram(device, self.vision_shared, self.presets[self.prompt_buckets[0]])

        self.prefix_shared = XVLAPrefixWeightsOnDevice(
            device, weights, self.registry, num_cameras=self.num_cameras, ncol=self.grid_x
        )
        self.action_shared = XVLAActionWeightsOnDevice(
            device, weights, self.registry, consts=self.prefix_shared.consts, ncol=self.grid_x, domain_id=self.domain_id
        )
        self.action_shared.upload_domain_and_schedule(self.domain_id, self.num_steps)

        self.prefix_progs: Dict[int, XVLAPrefixProgram] = {
            b: XVLAPrefixProgram(device, self.prefix_shared, self.presets[b]) for b in self.prompt_buckets
        }
        self.action_progs: Dict[int, XVLAActionProgram] = {
            b: XVLAActionProgram(device, self.action_shared, self.presets[b]) for b in self.prompt_buckets
        }

        dram = ttnn.DRAM_MEMORY_CONFIG

        def reg_tile(name: str, t: torch.Tensor, dtype=ttnn.bfloat16):
            td = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
            return self.registry.register(
                name,
                ttnn.from_torch(
                    t.to(td).contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram
                ),
            )

        # Shared fixed-address I/O tensors across buckets
        self.d_im2col = reg_tile("io/im2col", torch.zeros(self.num_cameras * 56 * 64, 160))
        self.d_img_feats = reg_tile("io/img_feats", torch.zeros(self.num_cameras * 2 * TILE, C.BART_D))
        self.d_noise = reg_tile("io/noise", torch.zeros(TILE, TILE), dtype=ttnn.float32)
        self.d_proprio = reg_tile("io/proprio", torch.zeros(TILE, TILE))
        self.d_out = reg_tile("io/out", torch.zeros(TILE, TILE), dtype=ttnn.float32)

        # Per-bucket fixed-address tensors
        self.d_txt: Dict[int, Any] = {}
        self.d_spt_pos: Dict[int, Any] = {}
        self.d_x_ctx: Dict[int, Any] = {}
        self.d_bart_msk: Dict[int, Any] = {}
        self.d_spt_msk: Dict[int, Any] = {}
        for b, pr in self.presets.items():
            self.d_txt[b] = reg_tile(f"io/b{b}/txt", torch.zeros(pr.bart_txt_t * TILE, C.BART_D))
            self.d_spt_pos[b] = reg_tile(f"io/b{b}/spt_pos", build_spt_pos_dynamic_tensor(weights, pr))
            self.d_x_ctx[b] = reg_tile(f"io/b{b}/x_ctx", build_x_ctx_constant_tail(weights, pr, self.domain_id))
            self.d_bart_msk[b] = reg_tile(f"io/b{b}/bart_msk", C.build_bart_attn_mask(b))
            self.d_spt_msk[b] = reg_tile(f"io/b{b}/spt_msk", C.build_spt_attn_mask(self.num_cameras, self.num_views, b))

        self.registry.seal()
        self._traces: Dict[int, Any] = {}
        self._txt_cache: Dict[Tuple[int, str], torch.Tensor] = {}
        self._last_uploaded_txt: Dict[int, Optional[str]] = {b: None for b in self.prompt_buckets}
        self._owns_device = False

        if warmup:
            self.capture_all_traces()

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str = "lerobot/xvla-libero",
        *,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        prompt_buckets: Sequence[int] = (50,),
        num_steps: int = 10,
        domain_id: Optional[int] = None,
        mm_fidelity: Optional[int] = None,
        att_fidelity: Optional[int] = None,
        flip_wrist_180: bool = True,
        warmup: bool = True,
    ) -> "XVLAMegakernel":
        weights = load_xvla_weights(repo_or_dir)
        dev = open_megakernel_device(device_id=device_id, dispatch=dispatch)
        inst = cls(
            dev,
            weights,
            prompt_buckets=prompt_buckets,
            num_steps=num_steps,
            domain_id=domain_id,
            mm_fidelity=mm_fidelity,
            att_fidelity=att_fidelity,
            dispatch=dispatch,
            flip_wrist_180=flip_wrist_180,
            warmup=warmup,
        )
        inst._owns_device = True
        return inst

    def _run_pipeline_eager(self, b: int) -> None:
        self.vision_prog.run(in_im2col=self.d_im2col, out_img_feats=self.d_img_feats)
        self.prefix_progs[b].run(
            img_feats=self.d_img_feats,
            txt_emb=self.d_txt[b],
            spt_pos_dyn=self.d_spt_pos[b],
            x_ctx=self.d_x_ctx[b],
            bart_msk=self.d_bart_msk[b],
        )
        self.action_progs[b].run(
            noise=self.d_noise,
            proprio=self.d_proprio,
            x_ctx=self.d_x_ctx[b],
            out=self.d_out,
            msk=self.d_spt_msk[b],
        )

    def capture_all_traces(self) -> None:
        """Warmup-compile all 3 stages across all buckets BEFORE capturing unified Metal traces."""
        import ttnn

        pending = [b for b in self.prompt_buckets if b not in self._traces]
        if not pending:
            return
        # Phase 1: Warmup-compile every bucket before ANY trace exists (zero post-trace allocations!)
        for b in pending:
            self._run_pipeline_eager(b)
            ttnn.synchronize_device(self.device)
        # Phase 2: Capture ONE sealed Metal trace per prompt bucket
        for b in pending:
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            self._run_pipeline_eager(b)
            ttnn.end_trace_capture(self.device, tid, cq_id=0)
            ttnn.synchronize_device(self.device)
            self._traces[b] = tid

    def reconfigure_runtime(self, *, num_steps: Optional[int] = None, domain_id: Optional[int] = None) -> None:
        """Change runtime ``num_steps`` (1..16) and/or ``domain_id`` (0..29) with ZERO trace recapture!"""
        import ttnn

        ns = self.num_steps if num_steps is None else int(num_steps)
        dom = self.domain_id if domain_id is None else int(domain_id)
        if ns == self.num_steps and dom == self.domain_id:
            return
        dom_changed = (dom != self.domain_id)
        self.num_steps = ns
        self.domain_id = dom
        self.action_shared.upload_domain_and_schedule(self.domain_id, self.num_steps)
        if dom_changed:
            for b, pr in self.presets.items():
                tail = build_x_ctx_constant_tail(self.weights, pr, self.domain_id).to(torch.bfloat16).contiguous()
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(tail, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                    self.d_x_ctx[b],
                )

    def _select_bucket(self, prompt_bucket: Optional[int], n_tokens: int) -> int:
        if prompt_bucket is not None:
            b = int(prompt_bucket)
            if b not in self.presets:
                raise ValueError(f"prompt_bucket={b} not compiled (available: {self.prompt_buckets})")
            return b
        for b in self.prompt_buckets:
            if n_tokens <= b:
                return b
        return self.prompt_buckets[-1]

    def predict(
        self,
        images: Sequence[np.ndarray | torch.Tensor],
        instruction: str,
        state: np.ndarray | torch.Tensor,
        *,
        seed: Optional[int] = 0,
        noise: Optional[torch.Tensor] = None,
        prompt_bucket: Optional[int] = None,
        num_steps: Optional[int] = None,
        domain_id: Optional[int] = None,
        already_normalized: bool = False,
        flip_wrist_180: Optional[bool] = None,
    ) -> XVLAPrediction:
        import ttnn

        t_all0 = time.perf_counter()
        if len(images) != self.num_cameras:
            raise ValueError(f"Expected {self.num_cameras} camera images, got {len(images)}")

        if num_steps is not None or domain_id is not None:
            self.reconfigure_runtime(num_steps=num_steps, domain_id=domain_id)

        # 1. Host preprocessing (exact LeRobot XVLA order)
        t_pre0 = time.perf_counter()
        fw = self.flip_wrist_180 if flip_wrist_180 is None else bool(flip_wrist_180)
        im2col_list = []
        for idx, img in enumerate(images):
            norm_img = C.preprocess_image_tensor(
                img,
                flip_180=(fw and idx == 1),
                already_normalized=already_normalized,
            )
            im2col_list.append(C.image_to_conv0_im2col_row_aligned(norm_img))
        im2col_host = torch.cat(im2col_list, dim=0).contiguous()  # [B*56*64, 160] bf16

        # Cached BART tokenization + embedding lookup
        default_b = self.prompt_buckets[0] if prompt_bucket is None else int(prompt_bucket)
        cache_key = (default_b, instruction)
        if cache_key in self._txt_cache:
            b = default_b
            txt_host = self._txt_cache[cache_key]
        else:
            b = default_b if prompt_bucket is not None else self._select_bucket(
                None, len(self.tokenizer._ensure().encode(str(instruction), add_special_tokens=True))
            )
            ids = self.tokenizer.tokenize(instruction, max_length=b)
            txt_host = build_text_plus_pos_tensor(self.weights, ids, b).to(torch.bfloat16).contiguous()
            self._txt_cache[(b, instruction)] = txt_host

        prop20 = C.libero_state8_to_xvla_proprio20(state)
        prop_t = torch.zeros(TILE, TILE, dtype=torch.bfloat16)
        prop_t[: C.CHUNK_SIZE, : C.DIM_PROPRIO] = prop20[None, :].to(torch.bfloat16)

        if noise is None:
            g = torch.Generator(device="cpu")
            g.manual_seed(int(0 if seed is None else seed))
            noise_30_20 = torch.randn(C.CHUNK_SIZE, C.DIM_ACTION, generator=g, dtype=torch.float32)
        else:
            noise_30_20 = noise.detach().to(torch.float32).reshape(C.CHUNK_SIZE, C.DIM_ACTION)
        noise_t = torch.zeros(TILE, TILE, dtype=torch.float32)
        noise_t[: C.CHUNK_SIZE, : C.DIM_ACTION] = noise_30_20
        preprocess_ms = (time.perf_counter() - t_pre0) * 1e3

        # 2. Fixed-address H2D uploads (0 allocations!)
        t_up0 = time.perf_counter()
        self.registry.verify()
        put = ttnn.copy_host_to_device_tensor
        put(ttnn.from_torch(im2col_host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.d_im2col)
        if self._last_uploaded_txt[b] != instruction:
            put(ttnn.from_torch(txt_host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.d_txt[b])
            self._last_uploaded_txt[b] = instruction
        put(ttnn.from_torch(prop_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.d_proprio)
        put(ttnn.from_torch(noise_t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), self.d_noise)
        upload_ms = (time.perf_counter() - t_up0) * 1e3

        # 3. Execute ONE sealed Metal trace (Vision + Prefix + Action Loop 100% on-device!)
        if b not in self._traces:
            self.capture_all_traces()
        t_dev0 = time.perf_counter()
        ttnn.execute_trace(self.device, self._traces[b], cq_id=0, blocking=True)
        device_ms = (time.perf_counter() - t_dev0) * 1e3

        # 4. Read back single [32, 32] fp32 output tile + EE6D postprocess
        t_post0 = time.perf_counter()
        out_raw = ttnn.to_torch(self.d_out).float()[: C.CHUNK_SIZE, : C.DIM_ACTION]
        out_20d = out_raw.clone()
        for gi in C.EE6D_GRIPPER_IDX:
            out_20d[:, gi] = torch.sigmoid(out_20d[:, gi])
        act_7d = np.asarray(C.ee6d_to_libero_action7(out_20d), dtype=np.float32)
        postprocess_ms = (time.perf_counter() - t_post0) * 1e3
        total_ms = (time.perf_counter() - t_all0) * 1e3

        return XVLAPrediction(
            actions_7d=act_7d,
            actions_20d=out_20d.numpy().astype(np.float32),
            prompt_bucket=b,
            num_steps=self.num_steps,
            domain_id=self.domain_id,
            device_ms=device_ms,
            upload_ms=upload_ms,
            preprocess_ms=preprocess_ms,
            postprocess_ms=postprocess_ms,
            total_ms=total_ms,
        )

    def benchmark_replay(self, prompt_bucket: int = 50, *, n_warmup: int = 5, n_iters: int = 25) -> Tuple[float, float, float]:
        """Measure pure on-device Metal trace replay latency (median, p10, p90 ms)."""
        import ttnn

        b = int(prompt_bucket)
        if b not in self._traces:
            self.capture_all_traces()
        tid = self._traces[b]
        for _ in range(n_warmup):
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=True)
        lats = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=True)
            lats.append((time.perf_counter() - t0) * 1e3)
        arr = np.asarray(lats, dtype=np.float64)
        return float(np.median(arr)), float(np.percentile(arr, 10)), float(np.percentile(arr, 90))

    def info(self) -> Dict[str, Any]:
        return {
            "model": "xvla-base-p150",
            "weights_repo": self.weights.repo_id,
            "profile": self.profile_name,
            "dispatch": self.dispatch_mode,
            "grid": f"{self.grid_x}x{self.grid_y}",
            "num_cameras": self.num_cameras,
            "num_views": self.num_views,
            "prompt_buckets": list(self.prompt_buckets),
            "num_steps": self.num_steps,
            "domain_id": self.domain_id,
            "mm_fidelity": self.mm_fidelity,
            "att_fidelity": self.att_fidelity,
            "kernel_digest": self.kernel_digest,
            "zero_recapture_ctrl_buf": True,
        }

    def close(self) -> None:
        import ttnn

        for tid in self._traces.values():
            try:
                ttnn.release_trace(self.device, tid)
            except Exception:
                pass
        self._traces.clear()
        self.registry.deallocate_all()
        if self._owns_device and self.device is not None:
            ttnn.close_device(self.device)
            self.device = None
