"""``Cosmos3NanoTPMegakernel``: Multi-Chip Tensor-Parallel (``TP=2`` ``1x2`` & ``TP=4`` ``1x4``) Persistent Blackhole Host.

3 modular persistent ``ttnn.generic_op`` mesh stages captured in sealed Metal traces per prompt bucket:
  0. ``C3N_VAE_ENC``       (replicated across chips, 4.26 ms, zero comm -> bit-identical ``X_VID[0..49]``)
  1. ``C3N_PREFIX_TP``     (Column-Parallel ``W_QKV``/``W_GU``, 1-pass local ``W_ATTN``, Row-Parallel
                            ``W_O``/``W_DOWN`` + Zero-DRAM Dual-NoC L1-to-L1 Fabric AllReduce) -> sharded ``(K_ALL, V_ALL)``
  2. ``C3N_GEN_DENOISE_TP`` (Multi-step Flow/UniPC/Euler loop with per-chip ``east_x`` bank-local DRAM,
                            1-pass local joint ``W_ATTN``, in-kernel Fabric AllReduce, & bit-identical ``UniPC`` step)
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tt_lerobot.megakernel.common import TILE, resolve_dispatch_profile
from tt_lerobot.megakernel.cosmos3_nano import config as C
from tt_lerobot.megakernel.cosmos3_nano.vae_program import (
    C3NVAEEncProgram,
    C3NVAEWeightsOnDevice,
    patchify_canvas_for_vae,
)
from tt_lerobot.megakernel.cosmos3_nano.weights import (
    Cosmos3NanoWeightsHandle,
    load_cosmos3_nano_weights,
)
from tt_lerobot.megakernel.fabric_tp.mesh import (
    MeshPersistentBufferRegistry,
    build_mesh_program,
    close_tp_mesh,
    discover_mesh_dram_halves,
    open_tp_mesh,
    pinned_threads,
    relax_dispatch_affinity,
    upload_replicated_mesh_tensor,
)
from .config import Cosmos3NanoTPPreset, cosmos3_nano_tp_kernel_digest, make_tp_preset
from .gen_program import C3NGenTPProgram, C3NGenTPWeightsOnDevice
from .prefix_program import C3NPrefixTPProgram, C3NPrefixTPWeightsOnDevice


@dataclass
class Cosmos3NanoTPPrediction:
    actions: np.ndarray            # [16, 7] LIBERO 7-DoF float32
    actions_10d: np.ndarray        # [16, 10] unnormalized 10D
    actions_norm: np.ndarray       # [16, 10] normalized model-space float32
    video_latents: Optional[torch.Tensor]
    prompt_bucket: int
    num_steps: int
    sampler: str
    tp_size: int
    device_ms: float
    vae_ms: float
    upload_ms: float
    preprocess_ms: float
    total_ms: float


class Cosmos3NanoTPMegakernel:
    """Multi-chip Tensor-Parallel (``TP in (2, 4)``) persistent Blackhole megakernel for Cosmos3-Nano."""

    def __init__(
        self,
        mesh: Any,
        weights: Cosmos3NanoWeightsHandle,
        *,
        tp_size: Optional[int] = None,
        prompt_buckets: Sequence[int] = C.SUPPORTED_PROMPT_BUCKETS,
        num_steps: int = C.DEFAULT_NUM_STEPS,
        sampler: str = C.DEFAULT_SAMPLER,
        sampling_shift: float = C.DEFAULT_SAMPLING_SHIFT,
        dt: Optional[float] = None,
        mm_fidelity: Optional[int] = None,
        att_fidelity: Optional[int] = None,
        dispatch: Optional[str] = None,
        load_vae: bool = True,
        relax_affinity: bool = True,
        keep_threads: Sequence[int] = (),
        warmup: bool = True,
    ) -> None:
        import ttnn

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
        self.num_cameras = C.NUM_CAMERAS
        self.prompt_buckets = tuple(sorted(int(b) for b in prompt_buckets))
        for b in self.prompt_buckets:
            if b not in C.SUPPORTED_PROMPT_BUCKETS:
                raise ValueError(f"Unsupported prompt_bucket={b}")

        self.chunk_size = int(weights.chunk_size)
        self.action_dim = int(weights.original_action_dim)
        self.num_steps = int(num_steps)
        self.sampler = str(sampler).strip().lower()
        self.sampling_shift = float(sampling_shift)
        self.dt = dt

        env_mf = os.environ.get("C3N_MM_FID")
        env_af = os.environ.get("C3N_ATT_FID")
        self.mm_fidelity = int(mm_fidelity if mm_fidelity is not None else (env_mf if env_mf else 2))
        self.att_fidelity = int(att_fidelity if att_fidelity is not None else (env_af if env_af else 2))

        self.kernel_digest = cosmos3_nano_tp_kernel_digest()
        self.halves = discover_mesh_dram_halves(mesh, ncol=self.grid_x)
        self.tokenizer = C.Cosmos3NanoTokenizer(
            Path(weights.snapshot_dir) / "tokenizer",
            view_description=weights.view_description,
            fps=weights.fps,
            chunk_size=self.chunk_size,
            use_state=False,
        )

        self.presets: Dict[int, Cosmos3NanoTPPreset] = {
            b: make_tp_preset(
                prompt_bucket=b,
                tp_size=self.tp_size,
                grid_x=self.grid_x,
                grid_y=self.grid_y,
                num_cameras=self.num_cameras,
                mm_fidelity=self.mm_fidelity,
                att_fidelity=self.att_fidelity,
            )
            for b in self.prompt_buckets
        }
        max_pt = max(p.pt for p in self.presets.values())

        # Allocate EVERY persistent mesh buffer across ALL 3 stages & ALL buckets BEFORE any trace capture!
        self.registry = MeshPersistentBufferRegistry()
        self.use_device_vae = bool(load_vae)
        self.vae_shared: Optional[C3NVAEWeightsOnDevice] = (
            C3NVAEWeightsOnDevice(mesh, weights, registry=self.registry) if self.use_device_vae else None
        )
        self.prefix_shared = C3NPrefixTPWeightsOnDevice(
            mesh,
            weights,
            max_pt=max_pt,
            registry=self.registry,
            tp_size=self.tp_size,
            ncol=self.grid_x,
            halves=self.halves,
        )
        self.gen_shared = C3NGenTPWeightsOnDevice(
            mesh,
            weights,
            max_pt=max_pt,
            registry=self.registry,
            tp_size=self.tp_size,
            consts=self.prefix_shared.consts,
            ncol=self.grid_x,
            halves=self.halves,
        )
        self.gen_shared.upload_schedule(
            self.num_steps, sampler=self.sampler, sampling_shift=self.sampling_shift, dt=self.dt
        )

        self.vae_prog: Optional[C3NVAEEncProgram] = (
            C3NVAEEncProgram(mesh, self.vae_shared, ncol=self.grid_x) if self.vae_shared is not None else None
        )
        self.prefix_progs: Dict[int, C3NPrefixTPProgram] = {
            b: C3NPrefixTPProgram(mesh, self.prefix_shared, self.presets[b]) for b in self.prompt_buckets
        }
        self.gen_progs: Dict[int, C3NGenTPProgram] = {
            b: C3NGenTPProgram(mesh, self.gen_shared, self.presets[b]) for b in self.prompt_buckets
        }

        dram = ttnn.DRAM_MEMORY_CONFIG
        self.bucket_bufs: Dict[int, Dict[str, Any]] = {}
        for b in self.prompt_buckets:
            p = self.presets[b].prompt_bucket
            g = C.GEN_ROWS_PAD
            self.bucket_bufs[b] = {
                "tokens": self.registry.register(
                    f"b{b}/tokens",
                    upload_replicated_mesh_tensor(
                        mesh,
                        torch.zeros(1, p, dtype=torch.int32),
                        dtype=ttnn.uint32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        memory_config=dram,
                    ),
                    require_uniform=True,
                ),
                "mask_2d": self.registry.register(
                    f"b{b}/mask_2d",
                    ttnn.allocate_tensor_on_device(ttnn.Shape([p, p]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram),
                    require_uniform=True,
                ),
                "cos_p": self.registry.register(
                    f"b{b}/cos_p",
                    ttnn.allocate_tensor_on_device(
                        ttnn.Shape([p, C.HEAD_DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram
                    ),
                    require_uniform=True,
                ),
                "sin_p": self.registry.register(
                    f"b{b}/sin_p",
                    ttnn.allocate_tensor_on_device(
                        ttnn.Shape([p, C.HEAD_DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram
                    ),
                    require_uniform=True,
                ),
                "mask_gen": self.registry.register(
                    f"b{b}/mask_gen",
                    ttnn.allocate_tensor_on_device(
                        ttnn.Shape([TILE, p + g]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram
                    ),
                    require_uniform=True,
                ),
                "cos_g": self.registry.register(
                    f"b{b}/cos_g",
                    ttnn.allocate_tensor_on_device(
                        ttnn.Shape([g, C.HEAD_DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram
                    ),
                    require_uniform=True,
                ),
                "sin_g": self.registry.register(
                    f"b{b}/sin_g",
                    ttnn.allocate_tensor_on_device(
                        ttnn.Shape([g, C.HEAD_DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram
                    ),
                    require_uniform=True,
                ),
            }

        self.vae_trace: Any = None
        self.prefix_traces: Dict[int, Any] = {}
        self.gen_only_traces: Dict[int, Any] = {}
        self.traces: Dict[int, Any] = {}      # [VAE +] PREFIX_TP + GEN_TP
        self.gen_traces: Dict[int, Any] = {}  # [VAE +] GEN_TP
        self._resident_prompt_kv: Optional[Tuple[int, str]] = None
        self._host_prompt_cache: Dict[Tuple[int, str], Dict[str, Any]] = {}
        self._owns_mesh = False
        self._prev_fabric = None
        self._relax_affinity = bool(relax_affinity)
        self._keep_threads = frozenset(keep_threads)
        if self._relax_affinity:
            relax_dispatch_affinity(self._keep_threads)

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
    ) -> "Cosmos3NanoTPMegakernel":
        weights = load_cosmos3_nano_weights(repo_or_dir)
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

    def _enqueue_vae(self) -> None:
        import ttnn

        if self.vae_prog is None or self.vae_shared is None:
            return
        sh = self.vae_shared
        pix = sh.pix
        x_vid = self.gen_shared.x_vid
        io = [
            pix, sh.b0, sh.b1, sh.b2, sh.b3, sh.bqkv, sh.bmout, x_vid,
            sh.w_arena, sh.vec, sh.consts, sh.optab,
        ]
        entries = {}
        for c in range(self.tp_size):
            self.vae_prog._desc.clear()
            entries[c] = self.vae_prog.build_descriptor(pix, x_vid)
        ttnn.generic_op(io, build_mesh_program(entries, self.tp_size))

    def _enqueue_prefix(self, bucket: int) -> None:
        bb = self.bucket_bufs[bucket]
        self.prefix_progs[bucket].run(bb["tokens"], bb["mask_2d"], bb["cos_p"], bb["sin_p"])

    def _enqueue_gen(self, bucket: int) -> None:
        bb = self.bucket_bufs[bucket]
        self.gen_progs[bucket].run(
            self.prefix_shared.k_all,
            self.prefix_shared.v_all,
            bb["mask_gen"],
            bb["cos_g"],
            bb["sin_g"],
        )

    def _get_cached_prompt_host(self, bucket: int, instruction: str, ids: Sequence[int]) -> Dict[str, Any]:
        import ttnn

        key = (bucket, instruction)
        cached = self._host_prompt_cache.get(key)
        if cached is not None:
            return cached
        inp = C.build_prompt_and_gen_inputs(ids, self.presets[bucket])
        entry = {
            "tokens": ttnn.from_torch(inp["tokens"], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            "mask_2d": ttnn.from_torch(inp["mask_2d"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "cos_p": ttnn.from_torch(inp["cos_p"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "sin_p": ttnn.from_torch(inp["sin_p"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "mask_gen": ttnn.from_torch(inp["mask_gen"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "cos_g": ttnn.from_torch(inp["cos_g"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "sin_g": ttnn.from_torch(inp["sin_g"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "n_valid_prefix": inp["n_valid_prefix"],
        }
        self._host_prompt_cache[key] = entry
        return entry

    def select_prompt_bucket(
        self, instruction: str, override: Optional[int] = None
    ) -> Tuple[int, List[int]]:
        ids = self.tokenizer.tokenize(instruction)
        seq_len = len(ids)
        if override is not None:
            b = int(override)
            if b not in self.presets:
                raise ValueError(f"prompt_bucket={b} not in {self.prompt_buckets}")
            if seq_len > b:
                raise ValueError(f"Tokenized prompt length {seq_len} exceeds bucket {b}")
            return b, ids
        for b in self.prompt_buckets:
            if seq_len <= b:
                return b, ids
        raise ValueError(f"Tokenized prompt length {seq_len} exceeds largest bucket {self.prompt_buckets[-1]}")

    def warmup(self) -> float:
        """Eager-compile all 3 mesh stages & buckets, seal persistent registry, & capture Metal traces."""
        import ttnn

        t0 = time.perf_counter()
        put = ttnn.copy_host_to_device_tensor

        self.gen_shared.upload_schedule(1, sampler="euler", sampling_shift=self.sampling_shift)

        for b in self.prompt_buckets:
            warm_str = "" if b < 192 else "Execute the robot action."
            ids = self.tokenizer.tokenize(warm_str)
            ph = self._get_cached_prompt_host(b, warm_str, ids)
            bb = self.bucket_bufs[b]
            for k in ("tokens", "mask_2d", "cos_p", "sin_p", "mask_gen", "cos_g", "sin_g"):
                put(ph[k], bb[k])
        ttnn.synchronize_device(self.mesh)

        # 1. Eager compile ALL stages & buckets (synchronize between eager mesh launches!)
        if self.vae_prog is not None:
            self._enqueue_vae()
            ttnn.synchronize_device(self.mesh)
        for b in self.prompt_buckets:
            self._enqueue_prefix(b)
            ttnn.synchronize_device(self.mesh)
            self._enqueue_gen(b)
            ttnn.synchronize_device(self.mesh)

        # 2. Seal persistent mesh buffer registry!
        self.registry.seal()

        # 3. Capture standalone + full + cached-prompt Metal traces per bucket
        def capture_one(fn):
            self.mesh.set_program_cache_misses_allowed(False)
            tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            try:
                fn()
            finally:
                ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
                self.mesh.set_program_cache_misses_allowed(True)
            ttnn.synchronize_device(self.mesh)
            return tid

        if self.vae_prog is not None and self.vae_trace is None:
            self.vae_trace = capture_one(self._enqueue_vae)

        for b in self.prompt_buckets:
            if b not in self.prefix_traces:
                self.prefix_traces[b] = capture_one(lambda bb=b: self._enqueue_prefix(bb))
            if b not in self.gen_only_traces:
                self.gen_only_traces[b] = capture_one(lambda bb=b: self._enqueue_gen(bb))
            if b not in self.traces:
                self.traces[b] = capture_one(
                    lambda bb=b: (self._enqueue_vae(), self._enqueue_prefix(bb), self._enqueue_gen(bb))
                )
            if b not in self.gen_traces:
                self.gen_traces[b] = capture_one(
                    lambda bb=b: (self._enqueue_vae(), self._enqueue_gen(bb))
                )

        if self._relax_affinity:
            relax_dispatch_affinity(self._keep_threads)

        # Restore configured runtime schedule (ZERO recompile, ZERO trace recapture!)
        self.gen_shared.upload_schedule(
            self.num_steps, sampler=self.sampler, sampling_shift=self.sampling_shift, dt=self.dt
        )
        self._resident_prompt_kv = None
        ttnn.synchronize_device(self.mesh)
        return time.perf_counter() - t0

    def reconfigure_runtime(
        self,
        *,
        num_steps: Optional[int] = None,
        sampler: Optional[str] = None,
        sampling_shift: Optional[float] = None,
        dt: Optional[float] = None,
    ) -> None:
        if num_steps is not None:
            if not 1 <= int(num_steps) <= C.MAX_NUM_STEPS:
                raise ValueError(f"num_steps={num_steps} outside 1..{C.MAX_NUM_STEPS}")
            self.num_steps = int(num_steps)
        if sampler is not None:
            self.sampler = str(sampler).strip().lower()
        if sampling_shift is not None:
            self.sampling_shift = float(sampling_shift)
        self.dt = dt
        self.gen_shared.upload_schedule(
            self.num_steps, sampler=self.sampler, sampling_shift=self.sampling_shift, dt=self.dt
        )

    def predict(
        self,
        images: Sequence[np.ndarray | torch.Tensor],
        instruction: str,
        state: Optional[np.ndarray | torch.Tensor] = None,
        *,
        seed: Optional[int] = 0,
        video_noise: Optional[torch.Tensor] = None,
        action_noise: Optional[torch.Tensor] = None,
        prompt_bucket: Optional[int] = None,
        num_steps: Optional[int] = None,
        sampler: Optional[str] = None,
        reuse_prompt_kv: bool = True,
        return_video: bool = False,
        verify_cross_chip: bool = False,
    ) -> Cosmos3NanoTPPrediction:
        """Run one closed-loop multi-chip Cosmos3-Nano chunk prediction via sealed Metal trace replay."""
        import ttnn

        del state
        if len(images) != self.num_cameras:
            raise ValueError(f"Expected {self.num_cameras} images [agentview, wrist], got {len(images)}")

        t_total0 = time.perf_counter()
        if num_steps is not None or sampler is not None:
            self.reconfigure_runtime(num_steps=num_steps, sampler=sampler)

        bucket, ids = self.select_prompt_bucket(instruction, override=prompt_bucket)
        prompt_host = self._get_cached_prompt_host(bucket, instruction, ids)

        pixel_gen = C.compose_libero_canvas(images[0], images[1])
        t_vae0 = time.perf_counter()
        pix_patch = patchify_canvas_for_vae(pixel_gen)
        h_pix = ttnn.from_torch(pix_patch, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        t_vae1 = time.perf_counter()

        g = (
            torch.Generator().manual_seed(0 if seed is None else int(seed))
            if (video_noise is None or action_noise is None)
            else None
        )
        if video_noise is None:
            vid_lat = torch.randn(
                1, C.VAE_Z_DIM, C.NUM_LATENT_FRAMES, C.LATENT_H, C.LATENT_W, generator=g, dtype=torch.float32
            )
        else:
            vid_lat = video_noise.float().clone()

        if action_noise is None:
            act_nz = torch.randn(C.CHUNK_SIZE, C.ORIGINAL_ACTION_DIM, generator=g, dtype=torch.float32)
        else:
            act_nz = action_noise.reshape(-1, action_noise.shape[-1]).float()[: C.CHUNK_SIZE, : C.ORIGINAL_ACTION_DIM]

        vid_pad = C.patchify_video_latents_padded(vid_lat)
        act_pad = torch.zeros(TILE, C.MAX_ACTION_DIM, dtype=torch.float32)
        act_pad[: C.CHUNK_SIZE, : C.ORIGINAL_ACTION_DIM] = act_nz

        h_vid = ttnn.from_torch(vid_pad, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        h_act = ttnn.from_torch(act_pad, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        t_pre1 = time.perf_counter()

        self.registry.verify()
        put = ttnn.copy_host_to_device_tensor
        if self.vae_shared is not None:
            put(h_pix, self.vae_shared.pix)
        put(h_vid, self.gen_shared.x_vid)
        put(h_act, self.gen_shared.x_act)

        prompt_key = (bucket, instruction)
        need_prefix = (not reuse_prompt_kv) or (self._resident_prompt_kv != prompt_key)
        if need_prefix:
            bb = self.bucket_bufs[bucket]
            for k in ("tokens", "mask_2d", "cos_p", "sin_p", "mask_gen", "cos_g", "sin_g"):
                put(prompt_host[k], bb[k])
        t_up1 = time.perf_counter()

        tid = self.traces[bucket] if need_prefix else self.gen_traces[bucket]
        ttnn.execute_trace(self.mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(self.mesh)
        t_dev1 = time.perf_counter()
        self._resident_prompt_kv = prompt_key

        # Read back from coord 0 (bit-identical across all chips!)
        act_shards = ttnn.get_device_tensors(self.gen_shared.x_act)
        act_out_norm = ttnn.to_torch(act_shards[0]).float()[: C.CHUNK_SIZE, : C.ORIGINAL_ACTION_DIM].clone()
        if verify_cross_chip:
            for c in range(1, self.tp_size):
                other = ttnn.to_torch(act_shards[c]).float()[: C.CHUNK_SIZE, : C.ORIGINAL_ACTION_DIM]
                diff = float((act_out_norm - other).abs().max().item())
                if diff > 5e-2:
                    raise RuntimeError(f"Cross-chip action divergence on coord {c}: max_diff={diff}")

        act_10d = C.unnormalize_actions_quantiles(act_out_norm, self.weights.action_q01, self.weights.action_q99)
        act_7d = C.convert_cosmos3_action_10d_to_libero_7d(act_10d)

        vid_out = None
        if return_video:
            vid_shards = ttnn.get_device_tensors(self.gen_shared.x_vid)
            vid_out_pad = ttnn.to_torch(vid_shards[0]).float().clone()
            vid_out = C.unpatchify_video_latents_padded(vid_out_pad)
        t_end = time.perf_counter()

        return Cosmos3NanoTPPrediction(
            actions=act_7d.numpy().astype(np.float32),
            actions_10d=act_10d.numpy().astype(np.float32),
            actions_norm=act_out_norm.numpy().astype(np.float32),
            video_latents=vid_out,
            prompt_bucket=bucket,
            num_steps=self.num_steps,
            sampler=self.sampler,
            tp_size=self.tp_size,
            device_ms=(t_dev1 - t_up1) * 1e3,
            vae_ms=(t_vae1 - t_vae0) * 1e3,
            upload_ms=(t_up1 - t_pre1) * 1e3,
            preprocess_ms=(t_pre1 - t_total0) * 1e3,
            total_ms=(t_end - t_total0) * 1e3,
        )

    def _bench_tid(self, tid: Any, *, n_warmup: int = 3, n_iters: int = 15) -> Tuple[float, float, float]:
        import ttnn

        self.registry.verify()
        for _ in range(n_warmup):
            ttnn.execute_trace(self.mesh, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(self.mesh)
        lats: List[float] = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            ttnn.execute_trace(self.mesh, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(self.mesh)
            lats.append((time.perf_counter() - t0) * 1e3)
        arr = np.asarray(lats, dtype=np.float64)
        return (
            round(float(np.median(arr)), 2),
            round(float(np.percentile(arr, 10)), 2),
            round(float(np.percentile(arr, 90)), 2),
        )

    def benchmark_vae(self, *, n_warmup: int = 3, n_iters: int = 15) -> Tuple[float, float, float]:
        assert self.vae_trace is not None
        return self._bench_tid(self.vae_trace, n_warmup=n_warmup, n_iters=n_iters)

    def benchmark_prefix(self, bucket: int = 192, *, n_warmup: int = 3, n_iters: int = 15) -> Tuple[float, float, float]:
        return self._bench_tid(self.prefix_traces[bucket], n_warmup=n_warmup, n_iters=n_iters)

    def benchmark_gen_only(
        self,
        bucket: int = 192,
        *,
        num_steps: Optional[int] = None,
        sampler: Optional[str] = None,
        n_warmup: int = 3,
        n_iters: int = 15,
    ) -> Tuple[float, float, float]:
        if num_steps is not None or sampler is not None:
            self.reconfigure_runtime(num_steps=num_steps, sampler=sampler)
        return self._bench_tid(self.gen_only_traces[bucket], n_warmup=n_warmup, n_iters=n_iters)

    def benchmark_replay(
        self,
        bucket: int,
        *,
        num_steps: Optional[int] = None,
        sampler: Optional[str] = None,
        full_pipeline: bool = True,
        n_warmup: int = 3,
        n_iters: int = 15,
    ) -> Tuple[float, float, float]:
        if num_steps is not None or sampler is not None:
            self.reconfigure_runtime(num_steps=num_steps, sampler=sampler)
        tid = self.traces[bucket] if full_pipeline else self.gen_traces[bucket]
        return self._bench_tid(tid, n_warmup=n_warmup, n_iters=n_iters)

    def dram_bytes_per_chip(self) -> int:
        """Exact per-chip DRAM footprint (bytes) across all registered persistent buffers."""
        import ttnn

        bpe = {
            ttnn.float32: 4.0,
            ttnn.uint32: 4.0,
            ttnn.bfloat16: 2.0,
            ttnn.bfloat8_b: 1088.0 / 1024.0,
        }
        total = 0
        for t in self.registry._buffers.values():
            if t.memory_config().buffer_type != ttnn.BufferType.DRAM:
                continue
            d0 = ttnn.get_device_tensors(t)[0]
            total += int(round(int(d0.volume()) * bpe.get(d0.dtype, 2.0)))
        return total

    def info(self) -> Dict[str, Any]:
        dram_b = self.dram_bytes_per_chip()
        return {
            "model": f"cosmos3-nano-tp{self.tp_size}",
            "weights_repo": self.weights.repo_id,
            "tp_size": self.tp_size,
            "mesh_shape": f"1x{self.tp_size}",
            "halves": [{"coord": h.coord, "east_x": h.east_x} for h in self.halves],
            "dispatch": self.dispatch_mode,
            "grid": f"{self.grid_x}x{self.grid_y}",
            "prompt_buckets": list(self.prompt_buckets),
            "num_steps": self.num_steps,
            "sampler": self.sampler,
            "mm_fidelity": self.mm_fidelity,
            "att_fidelity": self.att_fidelity,
            "dram_gib_per_chip": round(dram_b / (1024.0**3), 2),
            "dram_gb_per_chip": round(dram_b / 1e9, 2),
            "kernel_digest": self.kernel_digest,
            "stages": ["C3N_VAE_ENC", f"C3N_PREFIX_TP{self.tp_size}", f"C3N_GEN_DENOISE_TP{self.tp_size}"],
        }

    def release_traces(self) -> None:
        import ttnn

        if self.vae_trace is not None:
            try:
                ttnn.release_trace(self.mesh, self.vae_trace)
            except Exception:
                pass
            self.vae_trace = None
        for d in (self.prefix_traces, self.gen_only_traces, self.traces, self.gen_traces):
            for tid in d.values():
                try:
                    ttnn.release_trace(self.mesh, tid)
                except Exception:
                    pass
            d.clear()

    def close(self) -> None:
        self.release_traces()
        self.registry.deallocate_all()
        if self._owns_mesh and self.mesh is not None:
            close_tp_mesh(self.mesh, self._prev_fabric)
            self.mesh = None
            self.device = None
