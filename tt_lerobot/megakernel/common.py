"""Shared Blackhole persistent megakernel primitives: Compiled vs Runtime contracts, Device Open, & Trace Seal.

Every modular persistent megakernel in ``tt_lerobot.megakernel`` enforces two strict invariants
matching ``changh95/pi05-base-p150`` and ``changh95/vla-jepa-base-p150``:
  1. **Compiled vs Runtime Parameter Separation**:
     - ``CompiledPreset`` fixes static hardware/kernel geometry baked into ``compile_time_args``
       / ``#define`` (worker grid ``11x10`` scalable or ``12x10`` eth-dispatch, ``num_cameras``,
       ``prompt_bucket``, ``action_row_bucket``, tile dims, math fidelity).
     - ``RuntimeRequest`` supplies dynamic per-call / per-boot values passed via ``runtime_args``
       and fixed-address DRAM/L1 buffers (bank-striped weight arena addresses, ``num_steps``,
       ``dt``, decode position, per-request images, token IDs, masks, RoPE tables, state, noise).
  2. **Sealed Persistent Buffer Contract**:
     - All persistent buffers across all presets are allocated at model init BEFORE any Metal
       trace capture. Once the first ``begin_trace_capture`` fires, ``PersistentBufferRegistry``
       seals allocations and verifies fixed device addresses before every trace replay.
"""

from __future__ import annotations

import hashlib
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

# 64 KiB worker-L1 cut yields a 136,192 B kernel-config ring per persistent generic_op program
MEGAKERNEL_WORKER_L1_SIZE = 1_395_712
L1_RING_GATE_BYTES = 131_072  # 128 KiB hard gate
N_DRAM_BANKS = 8
TILE = 32


@dataclass(frozen=True)
class CompiledPreset:
    """Compile-time parameters baked into persistent ``ttnn.generic_op`` binaries."""

    name: str
    grid_x: int  # 11 (scalable / p300c / Tensix dispatch) or 12 (p150 non-scalable ETH dispatch)
    grid_y: int  # 10
    num_cameras: int
    prompt_bucket: int  # e.g. 32, 64, 128, 224
    action_row_bucket: int  # e.g. 32, 64
    mm_fidelity: int = 3  # HiFi3 default for vision/expert
    att_fidelity: int = 3
    extra_defines: Tuple[Tuple[str, str], ...] = ()

    @property
    def n_cores(self) -> int:
        return self.grid_x * self.grid_y


@dataclass
class RuntimeRequest:
    """Runtime parameters varying per boot (``num_steps``, ``dt``) or per request (fixed-address inputs)."""

    num_steps: int = 10
    dt: float = -0.1
    prompt_bucket: int = 32
    seed: Optional[int] = None
    extra_rt_args: Dict[str, Any] = field(default_factory=dict)


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def kernel_source_digest(paths: Iterable[str | Path]) -> str:
    """16-hex SHA256 digest over C++ kernel sources for reproducibility & manifest stamping."""
    h = hashlib.sha256()
    for p in sorted(str(Path(x).resolve()) for x in paths):
        h.update(Path(p).name.encode())
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:16]


def resolve_dispatch_profile(dispatch: Optional[str] = None) -> Tuple[str, str, int]:
    """Return ``(profile_name, dispatch_mode, grid_x)``."""
    mode = (dispatch or os.environ.get("TT_MK_DISPATCH") or os.environ.get("PI05_DISPATCH") or "tensix").strip().lower()
    if mode == "eth":
        return "non-scalable", "eth", 12
    if mode == "tensix":
        return "scalable", "tensix", 11
    raise ValueError(f"Unsupported dispatch mode {mode!r} (expected 'tensix' or 'eth')")


def open_megakernel_device(
    device_id: int = 0,
    *,
    dispatch: Optional[str] = None,
    trace_region_size: int = 16_000_000,
    l1_small_size: int = 24_576,
) -> Any:
    """Open one Blackhole device configured for persistent ``ttnn.generic_op`` megakernels + Metal trace."""
    import ttnn

    _, mode, expected_gx = resolve_dispatch_profile(dispatch)
    kw: Dict[str, Any] = {
        "device_id": int(device_id),
        "l1_small_size": int(l1_small_size),
        "worker_l1_size": MEGAKERNEL_WORKER_L1_SIZE,
        "trace_region_size": int(trace_region_size),
    }
    if mode == "eth":
        kw["dispatch_core_config"] = ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH)
    dev = ttnn.open_device(**kw)
    g = dev.compute_with_storage_grid_size()
    if int(g.x) < expected_gx:
        ttnn.close_device(dev)
        raise RuntimeError(
            f"Device grid {g.x}x{g.y} is narrower than requested dispatch={mode!r} ({expected_gx}x10). "
            "Use dispatch='tensix' (scalable 11x10)."
        )
    return dev


class PersistentBufferRegistry:
    """Enforces the fixed-address persistent buffer seal required for safe multi-bucket Metal traces."""

    def __init__(self) -> None:
        self._sealed = False
        self._buffers: Dict[str, Any] = {}
        self._addrs: Dict[str, int] = {}

    def register(self, name: str, tensor: Any) -> Any:
        if self._sealed:
            raise RuntimeError(
                f"PersistentBufferRegistry is sealed after trace capture: refusing late allocation {name!r}"
            )
        self._buffers[name] = tensor
        self._addrs[name] = int(tensor.buffer_address())
        return tensor

    def seal(self) -> None:
        self.verify()
        self._sealed = True

    def verify(self, names: Optional[Iterable[str]] = None) -> None:
        keys = list(names) if names is not None else list(self._buffers.keys())
        for k in keys:
            t = self._buffers[k]
            cur = int(t.buffer_address())
            if cur != self._addrs[k]:
                raise RuntimeError(
                    f"Persistent buffer {k!r} moved from 0x{self._addrs[k]:x} to 0x{cur:x} — trace invalid!"
                )

    def get(self, name: str) -> Any:
        return self._buffers[name]

    def deallocate_all(self) -> None:
        import ttnn

        for t in self._buffers.values():
            try:
                ttnn.deallocate(t)
            except Exception:
                pass
        self._buffers.clear()
        self._addrs.clear()
        self._sealed = False


def dram_bank_striped_memory_config(tiles_per_bank: int):
    """WIDTH_SHARDED over all 8 Blackhole DRAM banks: shard ``[tiles_per_bank * 32, 32]`` per bank."""
    import ttnn

    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(N_DRAM_BANKS - 1, 0))])
    shard = ttnn.ShardSpec(grid, [int(tiles_per_bank) * TILE, TILE], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, shard)


def upload_bank_striped_arena(device, arena_8_t_32_32: torch.Tensor, *, dtype=None):
    """Upload ``[8, T, 32, 32]`` tile streams to 8-bank WIDTH_SHARDED Blackhole DRAM."""
    import ttnn

    if dtype is None:
        dtype = ttnn.bfloat8_b
    b, t_cnt, h, w = arena_8_t_32_32.shape
    assert b == N_DRAM_BANKS and h == TILE and w == TILE
    # Layout [1, 1, T * 32, 8 * 32] so bank b owns columns [b*32 : (b+1)*32]
    dev_t = arena_8_t_32_32.permute(1, 2, 0, 3).contiguous().reshape(1, 1, t_cnt * TILE, N_DRAM_BANKS * TILE)
    return ttnn.from_torch(
        dev_t,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=dram_bank_striped_memory_config(t_cnt),
    )


def wilson_ci95(successes: int, total: int) -> Tuple[float, float]:
    """95% Wilson score confidence interval (percentages in [0, 100])."""
    if total <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = float(successes) / float(total)
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)) / denom
    return round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)


def make_lazy_asgi_app(name: str, model_factory, create_app_fn):
    """Zero-UMD ASGI 3.0 lifespan wrapper for ``uvicorn --lifespan on <mod>:app``.

    Defers model loading (and any ``ttnn`` / UMD import) until ASGI ``lifespan.startup``,
    delegates all HTTP traffic to ``create_app_fn(model)``, and cleanly calls ``model.close()``
    on ``lifespan.shutdown`` (SIGTERM).
    """
    import json

    state: Dict[str, Any] = {"model": None, "inner": None, "error": None}

    async def asgi(scope, receive, send):
        if scope["type"] == "lifespan":
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    try:
                        model = model_factory()
                        state["model"] = model
                        state["inner"] = create_app_fn(model)
                        await send({"type": "lifespan.startup.complete"})
                    except BaseException as exc:
                        state["error"] = f"{type(exc).__name__}: {exc}"
                        await send({"type": "lifespan.startup.failed", "message": state["error"]})
                        return
                elif msg["type"] == "lifespan.shutdown":
                    model = state["model"]
                    state["model"] = None
                    state["inner"] = None
                    if model is not None and hasattr(model, "close"):
                        model.close()
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        else:
            inner = state["inner"]
            if inner is None:
                body = json.dumps(
                    {
                        "status": "error" if state["error"] else "starting",
                        "model": name,
                        "error": state["error"],
                    }
                ).encode("utf-8")
                await send(
                    {
                        "type": "http.response.start",
                        "status": 503,
                        "headers": [(b"content-type", b"application/json")],
                    }
                )
                await send({"type": "http.response.body", "body": body})
                return
            await inner(scope, receive, send)

    return asgi

