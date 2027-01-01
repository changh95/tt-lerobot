"""``NATVLAMegakernel``: 3-stage persistent Blackhole megakernel with sealed buffers & 1-trace replay.

Pipeline captured in ONE unified Metal trace per prompt bucket on a single Blackhole chip:
  1. ``NAT_VISION``  (persistent ``ttnn.generic_op``): 12L SigLIP2-768 + PostLN + 2x2 Unshuffle + Projector
  2. ``NAT_PREFIX``  (persistent ``ttnn.generic_op``): On-device Multimodal Embed + 16L LFM2 Hybrid Prefill
     (10 ShortConv ``L_cache=3`` via bit-exact LoFi shift matrices + 6 FullAttention GQA=2 writing KV caches)
  3. ``NAT_DECODE``  (persistent ``ttnn.generic_op``): 1-Column-Per-Bank 64-core Multi-Step Autoregressive
     16L LFM2 Hybrid Decode (100% in-L1 conv_state & decode KV!) + 25,600-vocab ``bf16`` HiFi4 ``lm_head``
     + Exact On-Device Greedy Argmax -> NAT Detokenizer (``[32, action_dim]`` continuous actions)

Strict Zero-UMD at import time: importing this module never imports ``ttnn``.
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
from .decode_program import NATDecodeProgram, NATDecodeTensors
from .prefix_program import NATPrefixProgram, NATPrefixWeightsOnDevice
from .vision_program import NATVisionProgram
from .weights import NATVLAWeights, load_nat_vla_weights

KDIR = Path(__file__).resolve().parent / "kernels"


def nat_vla_kernel_digest() -> str:
    """16-hex SHA256 digest over all NAT-VLA C++ megakernel sources."""
    srcs = sorted(p for p in KDIR.iterdir() if p.suffix in (".cpp", ".hpp"))
    return kernel_source_digest(srcs)


@dataclass
class NATVLAPrediction:
    actions: np.ndarray        # [32, action_dim] float32 continuous actions in [-1, 1]
    nat_tokens: List[int]      # length 14, token indices in [0, 25599]
    vlm_tokens: List[int]      # length 14, VLM token IDs in [65801, 91400]
    prompt_bucket: int
    valid_len: int
    device_ms: float
    detok_ms: float
    upload_ms: float
    preprocess_ms: float
    total_ms: float


class NATVLAMegakernel:
    """Persistent Blackhole 3-stage megakernel host for LeRobot v0.7.1 ``nat_vla`` (``ahad-j/nat-vla-450m``)."""

    def __init__(
        self,
        device,
        weights: NATVLAWeights,
        *,
        num_cameras: int = 2,
        prompt_buckets: Sequence[int] = C.SUPPORTED_PROMPT_BUCKETS,
        action_dim: int = 7,
        setup: str = "franka panda robotic arm",
        control_mode: str = "end effector delta pose",
        bf16_decode: bool = True,
        mm_fidelity: Optional[int] = None,
        att_fidelity: Optional[int] = None,
        dec_mm_fidelity: Optional[int] = None,
        dec_att_fidelity: Optional[int] = None,
        dispatch: Optional[str] = None,
        warmup: bool = True,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
        self._owns_device = False
        self.profile_name, self.dispatch_mode, self.grid_x = resolve_dispatch_profile(dispatch)
        self.grid_y = 10
        self.num_cameras = int(num_cameras)
        if self.num_cameras not in (1, 2):
            raise ValueError(f"Unsupported num_cameras={self.num_cameras} (expected 1 or 2)")
        self.prompt_buckets = tuple(sorted(int(b) for b in prompt_buckets))
        for b in self.prompt_buckets:
            if b not in C.SUPPORTED_PROMPT_BUCKETS:
                raise ValueError(f"Unsupported prompt_bucket={b} (expected in {C.SUPPORTED_PROMPT_BUCKETS})")

        self.action_dim = int(action_dim)
        self.chunk_size = C.CHUNK_SIZE
        self.bf16_decode = bool(bf16_decode)

        env_mf = os.environ.get("NAT_VLA_MM_FID")
        env_af = os.environ.get("NAT_VLA_ATT_FID")
        env_dmf = os.environ.get("NAT_VLA_DEC_MM_FID")
        env_daf = os.environ.get("NAT_VLA_DEC_ATT_FID")
        self.mm_fidelity = int(mm_fidelity if mm_fidelity is not None else (env_mf if env_mf else 4))
        self.att_fidelity = int(att_fidelity if att_fidelity is not None else (env_af if env_af else 4))
        self.dec_mm_fidelity = int(dec_mm_fidelity if dec_mm_fidelity is not None else (env_dmf if env_dmf else 3))
        self.dec_att_fidelity = int(dec_att_fidelity if dec_att_fidelity is not None else (env_daf if env_daf else 3))

        self.kernel_digest = nat_vla_kernel_digest()
        eff_setup = weights.config_json.get("setup") or setup
        eff_control = weights.config_json.get("control_mode") or control_mode
        self.preprocessor = C.NATVLAPreprocessor(
            vlm_dir=weights.vlm_dir,
            tokenizer_dir=weights.tokenizer_dir,
            setup=eff_setup,
            control_mode=eff_control,
            action_dim=self.action_dim,
            state_q01=weights.state_q01,
            state_q99=weights.state_q99,
            action_min=weights.action_min,
            action_max=weights.action_max,
        )
        self.tokens_per_chunk = self.preprocessor.tokens_per_chunk

        # Build CompiledPreset per prompt bucket
        self.presets: Dict[int, C.NATVLACompiledPreset] = {
            b: C.make_preset(
                num_cameras=self.num_cameras,
                prompt_bucket=b,
                grid_x=self.grid_x,
                grid_y=self.grid_y,
                mm_fidelity=self.mm_fidelity,
                att_fidelity=self.att_fidelity,
            )
            for b in self.prompt_buckets
        }
        max_pt = max(p.pt for p in self.presets.values())

        # Allocate EVERY persistent DRAM tensor BEFORE sealing & trace capture!
        self.registry = PersistentBufferRegistry()
        self.vision_prog = NATVisionProgram(device, weights, self.presets[self.prompt_buckets[0]], self.registry)
        self.prefix_shared = NATPrefixWeightsOnDevice(
            device, weights, max_pt=max_pt, registry=self.registry, consts=self.vision_prog.consts, ncol=self.grid_x
        )
        self.prefix_progs: Dict[int, NATPrefixProgram] = {
            b: NATPrefixProgram(device, self.prefix_shared, self.presets[b]) for b in self.prompt_buckets
        }
        self.decode_tensors = NATDecodeTensors(
            device, weights, self.registry, bf16_weights=self.bf16_decode
        )
        self.decode_prog = NATDecodeProgram(
            device,
            self.decode_tensors,
            self.prefix_shared,
            ncol=self.grid_x,
            mm_fidelity=self.dec_mm_fidelity,
            att_fidelity=self.dec_att_fidelity,
        )

        dram = ttnn.DRAM_MEMORY_CONFIG
        self.patch_buf = self.registry.register(
            "req/patch",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.num_cameras * C.PATCHES_PER_CAM, C.S_HIDDEN]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                device,
                dram,
            ),
        )
        self.vis_out_buf = self.registry.register(
            "req/vis_out",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.num_cameras * C.TOKENS_PER_CAM, C.P_HIDDEN]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                device,
                dram,
            ),
        )

        # Per-bucket fixed-address prompt & control tensors
        self.bucket_bufs: Dict[int, Dict[str, Any]] = {}
        for b in self.prompt_buckets:
            p = self.presets[b].prefix_len
            dummy_ids = [1] * min(p, self.num_cameras * C.TOKENS_PER_CAM + 16)
            init_t = C.build_prefix_tensors(
                input_ids=dummy_ids, prefix_len=p, max_new_tokens=self.tokens_per_chunk
            )
            self.bucket_bufs[b] = {
                "tok_src": self.registry.register(
                    f"b{b}/tok_src",
                    ttnn.from_torch(
                        init_t["tok_src"],
                        dtype=ttnn.uint32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=device,
                        memory_config=dram,
                    ),
                ),
                "ctrl": self.registry.register(
                    f"b{b}/ctrl",
                    ttnn.from_torch(
                        init_t["ctrl"],
                        dtype=ttnn.uint32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=device,
                        memory_config=dram,
                    ),
                ),
                "mask_2d": self.registry.register(
                    f"b{b}/mask_2d",
                    ttnn.from_torch(
                        init_t["attn_mask_2d"],
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                        memory_config=dram,
                    ),
                ),
                "conv_mask": self.registry.register(
                    f"b{b}/conv_mask",
                    ttnn.from_torch(
                        init_t["conv_valid_mask"],
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                        memory_config=dram,
                    ),
                ),
                "cos_p": self.registry.register(
                    f"b{b}/cos_p",
                    ttnn.from_torch(
                        init_t["cos_p"],
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                        memory_config=dram,
                    ),
                ),
                "sin_p": self.registry.register(
                    f"b{b}/sin_p",
                    ttnn.from_torch(
                        init_t["sin_p"],
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                        memory_config=dram,
                    ),
                ),
                "vmask": self.registry.register(
                    f"b{b}/vmask",
                    ttnn.from_torch(
                        init_t["dec_vmask"],
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                        memory_config=dram,
                    ),
                ),
            }

        self.traces: Dict[int, Any] = {}
        self._resident_prompt_key: Dict[int, Tuple[int, Tuple[int, ...]]] = {}
        self._host_prompt_cache: Dict[Tuple[int, int, Tuple[int, ...]], Dict[str, Any]] = {}

        if warmup:
            self.warmup()

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str = C.DEFAULT_VLM_REPO,
        *,
        tokenizer_repo_or_dir: str = C.DEFAULT_TOKENIZER_REPO,
        device=None,
        device_id: int = 0,
        dispatch: Optional[str] = None,
        **kwargs,
    ) -> "NATVLAMegakernel":
        weights = load_nat_vla_weights(repo_or_dir, tokenizer_repo_or_dir=tokenizer_repo_or_dir)
        own_dev = device is None
        if own_dev:
            device = open_megakernel_device(device_id, dispatch=dispatch)
        inst = cls(device, weights, dispatch=dispatch, **kwargs)
        inst._owns_device = own_dev
        return inst

    def _enqueue_bucket(self, bucket: int) -> None:
        bb = self.bucket_bufs[bucket]
        self.vision_prog.run(self.patch_buf, self.vis_out_buf)
        self.prefix_progs[bucket].run(
            self.vis_out_buf,
            bb["tok_src"],
            bb["ctrl"],
            bb["mask_2d"],
            bb["conv_mask"],
            bb["cos_p"],
            bb["sin_p"],
        )
        self.decode_prog.run(bb["ctrl"], bb["vmask"])

    def warmup(self) -> float:
        """Compile all bucket programs eagerly, seal the persistent registry, then capture 1 trace per bucket."""
        import ttnn

        t0 = time.perf_counter()
        # 1. All eager passes FIRST (so no program-cache allocation collides with Metal trace capture)
        for b in self.prompt_buckets:
            if b not in self.traces:
                self._enqueue_bucket(b)
        ttnn.synchronize_device(self.device)

        # 2. Seal persistent DRAM buffer addresses!
        self.registry.seal()

        # 3. Capture ONE unified Metal trace per prompt bucket (NAT_VISION -> NAT_PREFIX -> NAT_DECODE)
        for b in self.prompt_buckets:
            if b in self.traces:
                continue
            self.device.set_program_cache_misses_allowed(False)
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            try:
                self._enqueue_bucket(b)
            finally:
                ttnn.end_trace_capture(self.device, tid, cq_id=0)
                self.device.set_program_cache_misses_allowed(True)
            self.traces[b] = tid
        ttnn.synchronize_device(self.device)
        return time.perf_counter() - t0

    def select_prompt_bucket(self, valid_len: int) -> int:
        vis_toks = self.num_cameras * C.TOKENS_PER_CAM
        for b in self.prompt_buckets:
            if valid_len <= vis_toks + b:
                return b
        raise ValueError(
            f"Prompt valid_len={valid_len} exceeds largest compiled bucket prefix_len={vis_toks + self.prompt_buckets[-1]}"
        )

    def _get_or_build_host_prompt(self, bucket: int, input_ids: Sequence[int], max_new_tokens: int) -> Dict[str, Any]:
        import ttnn

        key = (bucket, max_new_tokens, tuple(int(x) for x in input_ids))
        cached = self._host_prompt_cache.get(key)
        if cached is not None:
            return cached
        p = self.presets[bucket].prefix_len
        raw = C.build_prefix_tensors(input_ids=input_ids, prefix_len=p, max_new_tokens=max_new_tokens)
        entry = {
            "tok_src": ttnn.from_torch(raw["tok_src"], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            "ctrl": ttnn.from_torch(raw["ctrl"], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            "mask_2d": ttnn.from_torch(raw["attn_mask_2d"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "conv_mask": ttnn.from_torch(raw["conv_valid_mask"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "cos_p": ttnn.from_torch(raw["cos_p"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "sin_p": ttnn.from_torch(raw["sin_p"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "vmask": ttnn.from_torch(raw["dec_vmask"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            "valid_len": raw["valid_len"],
        }
        if len(self._host_prompt_cache) >= 64:
            self._host_prompt_cache.clear()
        self._host_prompt_cache[key] = entry
        return entry

    def predict_pretokenized(
        self,
        patches_bf16: torch.Tensor,
        input_ids: Sequence[int],
        *,
        action_dim: Optional[int] = None,
        prompt_bucket: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
        preprocess_ms: float = 0.0,
    ) -> NATVLAPrediction:
        """Run unified Metal trace replay on pre-tokenized patches & input_ids, then NAT-detokenize."""
        import ttnn

        t_start = time.perf_counter()
        if not self.traces:
            self.warmup()

        adim = self.action_dim if action_dim is None else int(action_dim)
        n_tok = self.tokens_per_chunk if max_new_tokens is None else int(max_new_tokens)
        ids_list = [int(x) for x in input_ids]
        valid_len = len(ids_list)
        bucket = self.select_prompt_bucket(valid_len) if prompt_bucket is None else int(prompt_bucket)
        if bucket not in self.traces:
            raise ValueError(f"Prompt bucket {bucket} not compiled (available: {self.prompt_buckets})")

        t_up0 = time.perf_counter()
        expected_rows = self.num_cameras * C.PATCHES_PER_CAM
        ph = patches_bf16.reshape(expected_rows, C.S_HIDDEN).to(torch.bfloat16).contiguous()
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(ph, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.patch_buf
        )

        pkey = (n_tok, tuple(ids_list))
        if self._resident_prompt_key.get(bucket) != pkey:
            hp = self._get_or_build_host_prompt(bucket, ids_list, n_tok)
            bb = self.bucket_bufs[bucket]
            ttnn.copy_host_to_device_tensor(hp["tok_src"], bb["tok_src"])
            ttnn.copy_host_to_device_tensor(hp["ctrl"], bb["ctrl"])
            ttnn.copy_host_to_device_tensor(hp["mask_2d"], bb["mask_2d"])
            ttnn.copy_host_to_device_tensor(hp["conv_mask"], bb["conv_mask"])
            ttnn.copy_host_to_device_tensor(hp["cos_p"], bb["cos_p"])
            ttnn.copy_host_to_device_tensor(hp["sin_p"], bb["sin_p"])
            ttnn.copy_host_to_device_tensor(hp["vmask"], bb["vmask"])
            self._resident_prompt_key[bucket] = pkey
        upload_ms = (time.perf_counter() - t_up0) * 1e3

        t_dev0 = time.perf_counter()
        ttnn.execute_trace(self.device, self.traces[bucket], cq_id=0, blocking=True)
        out_words = ttnn.to_torch(self.decode_tensors.out_tokens).view(-1).tolist()
        device_ms = (time.perf_counter() - t_dev0) * 1e3

        n_gen = int(out_words[0])
        nat_tokens = [int(x) for x in out_words[4 : 4 + n_gen]]
        vlm_tokens = [C.FIRST_ACTION_TOKEN + t for t in nat_tokens]

        t_det0 = time.perf_counter()
        actions = self.preprocessor.decode_nat_tokens(nat_tokens, action_dim=adim)
        detok_ms = (time.perf_counter() - t_det0) * 1e3

        total_ms = preprocess_ms + (time.perf_counter() - t_start) * 1e3
        return NATVLAPrediction(
            actions=actions,
            nat_tokens=nat_tokens,
            vlm_tokens=vlm_tokens,
            prompt_bucket=bucket,
            valid_len=valid_len,
            device_ms=device_ms,
            detok_ms=detok_ms,
            upload_ms=upload_ms,
            preprocess_ms=preprocess_ms,
            total_ms=total_ms,
        )

    def predict(
        self,
        images: Sequence[np.ndarray | torch.Tensor],
        instruction: str,
        state: Optional[np.ndarray | torch.Tensor] = None,
        *,
        setup: Optional[str] = None,
        control_mode: Optional[str] = None,
        action_dim: Optional[int] = None,
        prompt_bucket: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
    ) -> NATVLAPrediction:
        """Full end-to-end prediction: preprocess -> sealed Metal trace replay -> NAT detokenizer."""
        if len(images) != self.num_cameras:
            raise ValueError(f"Expected {self.num_cameras} camera images, got {len(images)}")
        t0 = time.perf_counter()
        patches, input_ids = self.preprocessor.preprocess_images_and_prompt(
            images, instruction, state, setup=setup, control_mode=control_mode
        )
        preprocess_ms = (time.perf_counter() - t0) * 1e3
        return self.predict_pretokenized(
            patches,
            input_ids,
            action_dim=action_dim,
            prompt_bucket=prompt_bucket,
            max_new_tokens=max_new_tokens,
            preprocess_ms=preprocess_ms,
        )

    def benchmark_replay(
        self,
        prompt_bucket: int = 128,
        *,
        n_iters: int = 50,
        warmup_iters: int = 5,
    ) -> Dict[str, Any]:
        """Measure pure unified Metal trace replay latency for ``prompt_bucket``."""
        import ttnn

        if not self.traces:
            self.warmup()
        if prompt_bucket not in self.traces:
            raise ValueError(f"Prompt bucket {prompt_bucket} not compiled (available: {self.prompt_buckets})")
        tid = self.traces[prompt_bucket]
        for _ in range(warmup_iters):
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=True)
        times: List[float] = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=True)
            times.append((time.perf_counter() - t0) * 1e3)
        times.sort()
        return {
            "prompt_bucket": int(prompt_bucket),
            "prefix_len": int(self.presets[prompt_bucket].prefix_len),
            "n_iters": int(n_iters),
            "median_ms": round(times[len(times) // 2], 3),
            "p10_ms": round(times[len(times) // 10], 3),
            "p90_ms": round(times[int(len(times) * 0.9)], 3),
            "min_ms": round(times[0], 3),
            "max_ms": round(times[-1], 3),
        }

    def info(self) -> Dict[str, Any]:
        return {
            "model": "nat-vla-450m",
            "policy_type": "nat_vla",
            "architecture": "SigLIP2-768(12L)+MLPProj -> LFM2-350M(10xShortConv+6xFullAttn) -> NAT-25600-Autoregressive",
            "grid": [self.grid_x, self.grid_y],
            "dispatch_profile": self.profile_name,
            "num_cameras": self.num_cameras,
            "prompt_buckets": list(self.prompt_buckets),
            "chunk_size": self.chunk_size,
            "action_dim": self.action_dim,
            "tokens_per_chunk": self.tokens_per_chunk,
            "bf16_decode": self.bf16_decode,
            "mm_fidelity": self.mm_fidelity,
            "att_fidelity": self.att_fidelity,
            "dec_mm_fidelity": self.dec_mm_fidelity,
            "dec_att_fidelity": self.dec_att_fidelity,
            "bank_columns": list(self.decode_tensors.bcols.cols),
            "bank_mapping": list(self.decode_tensors.bcols.col_banks),
            "east_x": self.decode_tensors.bcols.east_x,
            "sealed": bool(self.registry._sealed),
            "registered_buffers": len(self.registry._addrs),
            "traces_captured": sorted(self.traces.keys()),
            "kernel_digest": self.kernel_digest,
        }

    def close(self) -> None:
        if self.device is None:
            return
        import ttnn

        for tid in list(self.traces.values()):
            try:
                ttnn.release_trace(self.device, tid)
            except Exception:
                pass
        self.traces.clear()
        self.registry.deallocate_all()
        if self._owns_device:
            try:
                ttnn.close_device(self.device)
            except Exception:
                pass
            self._owns_device = False
        self.device = None
