"""Blackhole Multi-Chip Persistent Megakernel Fabric TP Host Infrastructure.

Supports:
  - ``TP=2``: ``1x2`` mesh on a single ``p300c`` board under ``FABRIC_1D`` (2 intra-board 400G ETH links)
  - ``TP=4``: ``1x4`` ring mesh on ``p300x2`` (QuietBox 2) under ``FABRIC_2D_TORUS_X`` (4 bidirectional ETH links/chip)

Critical QuietBox 2 hardware invariant handled automatically:
  - Chip 2 (``03:00.0``) has right-bank ``NOC_0`` DRAM workers at ``east_x = 5``, while Chips 0/1/3 have
    ``east_x = 6``. ``discover_mesh_dram_halves(mesh, ncol)`` queries the DRAM bank assignment **per mesh
    coordinate** so every chip packs its own bank-local weight arenas and routes fabric AllReduce packets
    directly to each peer chip's exact owner columns without extra copies.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

import torch

from tt_lerobot.megakernel.common import (
    L1_RING_GATE_BYTES,
    MEGAKERNEL_WORKER_L1_SIZE,
    N_DRAM_BANKS,
    TILE,
    dram_bank_striped_memory_config,
    resolve_dispatch_profile,
)

KDIR_FABRIC_TP = Path(__file__).resolve().parent / "kernels"
NOOP_KERNEL = str(KDIR_FABRIC_TP / "noop.cpp")

FT_LINKS_PER_DIR = 2
FT_COUNTER_STRIDE_BYTES = 16
FT_COUNTER_WORDS = 16  # 16 monotonic/base slots * 16 B = 256 B per sender core


@dataclass(frozen=True)
class DramHalves:
    """Per-coordinate Blackhole NOC_0 DRAM bank half-split (handles Chip 2 east_x=5 vs Chip 3 east_x=6)."""

    coord: int
    east_x: int
    west_banks: Tuple[int, ...]
    east_banks: Tuple[int, ...]


@dataclass(frozen=True)
class SenderSpec:
    """One Row-9 fabric sender core's logical coordinates and Ethernet link routing."""

    sender_idx: int     # 0..1 for TP=2, 0..3 for TP=4
    core_x: int         # logical x on Row WF_Y (e.g. 0..N_SENDERS-1)
    core_y: int         # WF_Y (9)
    direction: int      # +1 or -1 around the 1D mesh/ring
    link: int           # 0 or 1
    half_idx: int       # 0 = West pairs [0..n_pairs/2), 1 = East pairs [n_pairs/2..n_pairs)
    peer_sender_idx: int  # destination sender index on remote chip receiving our atomic inc


def split_we(total: int, x: int, ncol: int, east_x: int) -> Tuple[int, int]:
    """50/50 West/East column split of ``total`` (even) groups -> ``(p0_x, np_x)``."""
    assert total % 2 == 0, total
    half = total // 2
    if x < east_x:
        nw = east_x
        lx = x
        np_x = half // nw + (1 if lx < (half % nw) else 0)
        p0_x = lx * (half // nw) + min(lx, half % nw)
        return p0_x, np_x
    ne = ncol - east_x
    lx = x - east_x
    np_x = half // ne + (1 if lx < (half % ne) else 0)
    p0_x = half + lx * (half // ne) + min(lx, half % ne)
    return p0_x, np_x


def sender_specs_for_tp(tp_size: int, wf_y: int = 9, x0: Optional[int] = None) -> List[SenderSpec]:
    """Canonical Row-``wf_y`` fabric sender specs for ``TP=2`` (2 links) or ``TP=4`` (4 bidirectional links).

    Default (``x0=None``) places senders on non-straggler columns ``(4, 9), (9, 9)`` for ``TP=2`` and
    ``(3, 9), (8, 9), (4, 9), (9, 9)`` for ``TP=4`` so senders finish ``feed_w`` early and overlap
    Fabric AllReduce with the 7-pair straggler columns on both ``east_x=5`` (Chip 2) and ``east_x=6`` (Chip 3).
    """
    if tp_size == 2:
        xs = (4, 9) if x0 is None else (x0 + 0, x0 + 1)
        return [
            SenderSpec(sender_idx=0, core_x=xs[0], core_y=wf_y, direction=1, link=0, half_idx=0, peer_sender_idx=0),
            SenderSpec(sender_idx=1, core_x=xs[1], core_y=wf_y, direction=1, link=1, half_idx=1, peer_sender_idx=1),
        ]
    if tp_size == 4:
        xs = (3, 8, 4, 9) if x0 is None else (x0 + 0, x0 + 1, x0 + 2, x0 + 3)
        return [
            SenderSpec(sender_idx=0, core_x=xs[0], core_y=wf_y, direction=+1, link=0, half_idx=0, peer_sender_idx=2),
            SenderSpec(sender_idx=1, core_x=xs[1], core_y=wf_y, direction=+1, link=1, half_idx=1, peer_sender_idx=3),
            SenderSpec(sender_idx=2, core_x=xs[2], core_y=wf_y, direction=-1, link=0, half_idx=0, peer_sender_idx=0),
            SenderSpec(sender_idx=3, core_x=xs[3], core_y=wf_y, direction=-1, link=1, half_idx=1, peer_sender_idx=1),
        ]
    raise ValueError(f"Unsupported tp_size={tp_size} (expected 2 or 4)")


def pinned_threads() -> FrozenSet[int]:
    """Snapshot thread IDs pinned to a single CPU prior to opening a mesh device."""
    out = set()
    try:
        for tid in os.listdir("/proc/self/task"):
            try:
                if len(os.sched_getaffinity(int(tid))) == 1:
                    out.add(int(tid))
            except OSError:
                pass
    except OSError:
        pass
    return frozenset(out)


def relax_dispatch_affinity(keep: Iterable[int] = ()) -> int:
    """Widen tt-metal's 1-CPU-pinned per-chip dispatch threads to the process's full CPU mask."""
    keep_set = frozenset(keep)
    try:
        proc_mask = os.sched_getaffinity(0)
    except OSError:
        return 0
    if len(proc_mask) <= 1:
        return 0
    widened = 0
    try:
        for tid_s in os.listdir("/proc/self/task"):
            tid = int(tid_s)
            if tid in keep_set:
                continue
            try:
                if len(os.sched_getaffinity(tid)) == 1:
                    os.sched_setaffinity(tid, proc_mask)
                    widened += 1
            except OSError:
                pass
    except OSError:
        pass
    return widened


def core_range(x: int = 0, y: int = 0, x1: Optional[int] = None, y1: Optional[int] = None):
    import ttnn

    a = ttnn.CoreCoord(int(x), int(y))
    b = ttnn.CoreCoord(int(x if x1 is None else x1), int(y if y1 is None else y1))
    return ttnn.CoreRangeSet([ttnn.CoreRange(a, b)])


def fabric_node_id(mesh, coord: int):
    import ttnn

    return mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, int(coord)))


def open_tp_mesh(
    tp_size: int,
    *,
    dispatch: Optional[str] = None,
    trace_region_size: int = 16_000_000,
    l1_small_size: int = 24_576,
    relax_affinity: bool = True,
) -> Tuple[Any, Any]:
    """Enable Fabric (``FABRIC_1D`` for TP=2, ``FABRIC_2D_TORUS_X`` for TP=4 ring) & open a ``1 x tp_size`` MeshDevice.

    Note: on QuietBox 2 (``2x p300c``, non-UBB-galaxy), ``FABRIC_1D_RING`` downgrades to ``FabricType::MESH``
    (dropping the ``D0 <-> D3`` wrap edge), whereas ``FABRIC_2D_TORUS_X`` with ``bh_1_4_line_ring.textproto``
    preserves the full 4-chip bidirectional ring with 2 ETH channels/edge.

    Returns ``(mesh_device, prev_fabric_config)``.
    """
    import ttnn

    if tp_size not in (2, 4):
        raise ValueError(f"Unsupported tp_size={tp_size} (expected 2 or 4)")
    _, mode, expected_gx = resolve_dispatch_profile(dispatch)
    target_fabric = ttnn.FabricConfig.FABRIC_1D if tp_size == 2 else ttnn.FabricConfig.FABRIC_2D_TORUS_X

    prev_fabric = ttnn.get_fabric_config()
    keep = pinned_threads()
    if prev_fabric != target_fabric:
        if prev_fabric != ttnn.FabricConfig.DISABLED:
            raise RuntimeError(
                f"Fabric is already configured as {prev_fabric}, expected DISABLED or {target_fabric}"
            )
        ttnn.set_fabric_config(target_fabric)

    kw: Dict[str, Any] = {
        "l1_small_size": int(l1_small_size),
        "worker_l1_size": MEGAKERNEL_WORKER_L1_SIZE,
        "trace_region_size": int(trace_region_size),
    }
    if mode == "eth":
        kw["dispatch_core_config"] = ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH)

    mesh = None
    try:
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, int(tp_size)), **kw)
        g = mesh.compute_with_storage_grid_size()
        if int(g.x) < expected_gx or int(g.y) < 10:
            raise RuntimeError(
                f"Mesh grid {g.x}x{g.y} is smaller than required {expected_gx}x10 for dispatch={mode!r}"
            )
        verify_mesh_fabric_links(mesh, tp_size, links=FT_LINKS_PER_DIR)
        if relax_affinity:
            relax_dispatch_affinity(keep)
    except BaseException:
        if mesh is not None:
            ttnn.close_mesh_device(mesh)
        if prev_fabric != target_fabric:
            ttnn.set_fabric_config(prev_fabric)
        raise
    return mesh, prev_fabric


def close_tp_mesh(mesh: Any, prev_fabric: Any = None) -> None:
    """Close ``mesh`` and restore ``prev_fabric`` (defaults to ``FabricConfig.DISABLED``)."""
    import ttnn

    if mesh is not None:
        try:
            ttnn.close_mesh_device(mesh)
        finally:
            ttnn.set_fabric_config(
                ttnn.FabricConfig.DISABLED if prev_fabric is None else prev_fabric
            )


def discover_mesh_dram_halves(mesh: Any, ncol: int = 11) -> List[DramHalves]:
    """Query per-coordinate NOC_0 DRAM bank halves across every chip in the ``1 x TP`` mesh."""
    import ttnn

    tp_size = int(tuple(mesh.shape)[1])
    out: List[DramHalves] = []
    for c in range(tp_size):
        coord = ttnn.MeshCoordinate(0, c)
        bank_map = mesh.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0, coord)
        if isinstance(bank_map, dict):
            opt0 = [(int(bank_map[b].x), int(bank_map[b].y)) for b in range(N_DRAM_BANKS)]
        else:
            opt0 = [(int(cc.x), int(cc.y)) for cc in bank_map]
        west_banks = tuple(b for b, (cx, _) in enumerate(opt0) if cx == 0)
        east_banks = tuple(b for b, (cx, _) in enumerate(opt0) if cx > 0)
        assert len(west_banks) == 4 and len(east_banks) == 4, (c, opt0)
        east_x = opt0[east_banks[0]][0]
        assert 1 <= east_x < ncol, f"Unexpected east_x={east_x} on coord {c} for ncol={ncol}"
        out.append(DramHalves(coord=c, east_x=int(east_x), west_banks=west_banks, east_banks=east_banks))
    return out


def call_setup_fabric_connection(mesh: Any, src_n: Any, dst_n: Any, link: int, pd: Any, core: Any):
    """Compat wrapper supporting both 6-arg (newer tt-metal) and 5-arg (tt-metal 668c290) setup_fabric_connection."""
    import ttnn

    try:
        return ttnn.setup_fabric_connection(mesh, src_n, dst_n, link, pd, core)
    except TypeError:
        return ttnn.setup_fabric_connection(src_n, dst_n, link, pd, core)


def verify_mesh_fabric_links(mesh: Any, tp_size: int, links: int = FT_LINKS_PER_DIR) -> None:
    """Verify every required 1-hop neighbor link exists before building programs."""
    import ttnn

    for c in range(tp_size):
        peers = [c ^ 1] if tp_size == 2 else [(c + 1) % tp_size, (c - 1) % tp_size]
        src_n = fabric_node_id(mesh, c)
        for peer in peers:
            dst_n = fabric_node_id(mesh, peer)
            for link in range(links):
                pd = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
                call_setup_fabric_connection(mesh, src_n, dst_n, link, pd, ttnn.CoreCoord(0, 0))


def setup_tp_fabric_connections(
    mesh: Any,
    coord: int,
    tp_size: int,
    pd: Any,
    specs: Sequence[SenderSpec],
) -> Dict[Tuple[int, int], List[int]]:
    """Attach fabric EDM sender connections to ``pd`` for each sender core of coordinate ``coord``.

    Returns ``{(core_x, core_y): fabric_rt_args}`` (3 uint32 words per connection on 1D fabric).
    """
    import ttnn

    src_n = fabric_node_id(mesh, coord)
    out: Dict[Tuple[int, int], List[int]] = {}
    for sp in specs:
        peer = (coord ^ 1) if tp_size == 2 else ((coord + sp.direction) % tp_size)
        dst_n = fabric_node_id(mesh, peer)
        core = ttnn.CoreCoord(sp.core_x, sp.core_y)
        args = list(call_setup_fabric_connection(mesh, src_n, dst_n, sp.link, pd, core))
        out[(sp.core_x, sp.core_y)] = args
    return out


def allocate_tp_epoch_counters(
    mesh: Any,
    specs: Sequence[SenderSpec],
    *,
    n_words: int = FT_COUNTER_WORDS,
) -> Any:
    """Allocate persistent L1 uint32 epoch counters sharded across the fabric sender cores on every chip.

    Guaranteed identical L1 address across all chips and all sender cores; never reset across trace replays.
    """
    import ttnn

    n_senders = len(specs)
    crs = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(s.core_x, s.core_y), ttnn.CoreCoord(s.core_x, s.core_y)) for s in specs]
    )
    u32_per_core = int(n_words) * (FT_COUNTER_STRIDE_BYTES // 4)
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(crs, [1, u32_per_core], ttnn.ShardOrientation.ROW_MAJOR),
    )
    t = ttnn.from_torch(
        torch.zeros(n_senders, u32_per_core, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=mc,
    )
    addrs = {int(d.buffer_address()) for d in ttnn.get_device_tensors(t)}
    if len(addrs) != 1:
        ttnn.deallocate(t)
        raise RuntimeError(f"TP epoch counter block has non-uniform addresses across chips: {sorted(addrs)}")
    return t


def upload_replicated_mesh_tensor(
    mesh: Any,
    tensor: torch.Tensor,
    *,
    dtype: Any,
    layout: Any,
    memory_config: Any = None,
) -> Any:
    """Upload one tensor replicated identically onto every chip of ``mesh`` and verify uniform address."""
    import ttnn

    if memory_config is None:
        memory_config = ttnn.DRAM_MEMORY_CONFIG
    t = ttnn.from_torch(
        tensor.contiguous(),
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=memory_config,
    )
    addrs = {int(d.buffer_address()) for d in ttnn.get_device_tensors(t)}
    if len(addrs) != 1:
        ttnn.deallocate(t)
        raise RuntimeError(f"Replicated mesh tensor got non-uniform addresses: {sorted(addrs)}")
    return t


def upload_sharded_mesh_tensor(
    mesh: Any,
    per_chip_tensors: Sequence[torch.Tensor],
    *,
    dtype: Any,
    layout: Any,
    memory_config: Any = None,
) -> Any:
    """Upload distinct per-chip tensors onto ``mesh`` via ``ShardTensorToMesh(dim=0)`` with identical address."""
    import ttnn

    if memory_config is None:
        memory_config = ttnn.DRAM_MEMORY_CONFIG
    tp_size = int(tuple(mesh.shape)[1])
    assert len(per_chip_tensors) == tp_size, (len(per_chip_tensors), tp_size)
    cat = torch.cat([x.contiguous() for x in per_chip_tensors], dim=0).contiguous()
    t = ttnn.from_torch(
        cat,
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=memory_config,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )
    addrs = {int(d.buffer_address()) for d in ttnn.get_device_tensors(t)}
    if len(addrs) != 1:
        ttnn.deallocate(t)
        raise RuntimeError(f"Sharded mesh tensor got non-uniform addresses: {sorted(addrs)}")
    return t


def upload_sharded_bank_striped_arena(
    mesh: Any,
    per_chip_arenas_8_t_32_32: Sequence[torch.Tensor],
    *,
    dtype: Any = None,
) -> Any:
    """Upload distinct per-chip 8-bank ``[8, T, 32, 32]`` DRAM arenas onto ``mesh`` (each packed for its chip's ``east_x``)."""
    import ttnn

    if dtype is None:
        dtype = ttnn.bfloat8_b
    tp_size = int(tuple(mesh.shape)[1])
    assert len(per_chip_arenas_8_t_32_32) == tp_size, (len(per_chip_arenas_8_t_32_32), tp_size)
    t_cnt = int(per_chip_arenas_8_t_32_32[0].shape[1])
    shards: List[torch.Tensor] = []
    for arena in per_chip_arenas_8_t_32_32:
        b, tc, h, w = arena.shape
        assert b == N_DRAM_BANKS and tc == t_cnt and h == TILE and w == TILE, arena.shape
        shards.append(
            arena.permute(1, 2, 0, 3).contiguous().reshape(1, 1, t_cnt * TILE, N_DRAM_BANKS * TILE)
        )
    return upload_sharded_mesh_tensor(
        mesh,
        shards,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_config=dram_bank_striped_memory_config(t_cnt),
    )


def noop_program() -> Any:
    """Idle coordinate program: empty BRISC kernel on core (0, 0) so MeshProgramDescriptor covers all coords."""
    import ttnn

    rt = ttnn.RuntimeArgs()
    rt[0][0] = []
    k = ttnn.KernelDescriptor(
        kernel_source=NOOP_KERNEL,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_range(0, 0),
        compile_time_args=[],
        runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
        ),
    )
    return ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])


def build_mesh_program(entries: Dict[int, Any], tp_size: int) -> Any:
    """Build a ``ttnn.MeshProgramDescriptor`` covering EVERY coordinate ``0..tp_size-1`` (fills gaps with no-op)."""
    import ttnn

    bad = set(entries) - set(range(tp_size))
    if bad:
        raise ValueError(f"Coordinates {sorted(bad)} outside 1 x {tp_size} mesh")
    mpd = ttnn.MeshProgramDescriptor()
    for c in range(tp_size):
        cr = ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, c), ttnn.MeshCoordinate(0, c))
        mpd[cr] = entries[c] if c in entries else noop_program()
    return mpd


class MeshPersistentBufferRegistry:
    """Fixed-address persistent buffer seal verifying EVERY shard address across ALL chips before trace replay."""

    def __init__(self) -> None:
        self._sealed = False
        self._buffers: Dict[str, Any] = {}
        self._addrs: Dict[str, Tuple[int, ...]] = {}

    def register(self, name: str, tensor: Any, *, require_uniform: bool = False) -> Any:
        import ttnn

        if self._sealed:
            raise RuntimeError(
                f"MeshPersistentBufferRegistry is sealed after trace capture: refusing late allocation {name!r}"
            )
        dts = ttnn.get_device_tensors(tensor)
        addrs = tuple(int(d.buffer_address()) for d in dts)
        if require_uniform and len(set(addrs)) != 1:
            raise RuntimeError(f"Buffer {name!r} has non-uniform addresses across mesh: {[hex(a) for a in addrs]}")
        self._buffers[name] = tensor
        self._addrs[name] = addrs
        return tensor

    def seal(self) -> None:
        self.verify()
        self._sealed = True

    def verify(self, names: Optional[Iterable[str]] = None) -> None:
        import ttnn

        keys = list(names) if names is not None else list(self._buffers.keys())
        for k in keys:
            t = self._buffers[k]
            cur = tuple(int(d.buffer_address()) for d in ttnn.get_device_tensors(t))
            if cur != self._addrs[k]:
                raise RuntimeError(
                    f"Mesh persistent buffer {k!r} moved from {[hex(a) for a in self._addrs[k]]} "
                    f"to {[hex(a) for a in cur]} — trace invalid!"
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


def check_mesh_elf_ring(cache_dir: str | Path, kernel_names: Dict[str, str]) -> Dict[str, Any]:
    """Measure 5-RISC ELF text+rodata+data size in ``TT_METAL_CACHE`` for a persistent megakernel program.

    ``kernel_names`` maps ``{"brisc": "cg_tp_brisc", "ncrisc": "cg_tp_ncrisc", "trisc": "cg_tp_trisc"}``.
    """
    root = Path(cache_dir)
    ris_sizes: Dict[str, int] = {}
    role_map = [
        ("brisc", kernel_names["brisc"], "brisc.elf"),
        ("ncrisc", kernel_names["ncrisc"], "ncrisc.elf"),
        ("trisc0", kernel_names["trisc"], "trisc0.elf"),
        ("trisc1", kernel_names["trisc"], "trisc1.elf"),
        ("trisc2", kernel_names["trisc"], "trisc2.elf"),
    ]
    for role, ksub, elf_name in role_map:
        cands = sorted(root.rglob(f"*{ksub}*/**/{elf_name}"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not cands:
            cands = sorted(
                (p for p in root.rglob(elf_name) if ksub in str(p)),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        if not cands:
            ris_sizes[role] = -1
            continue
        elf = cands[0]
        try:
            out = subprocess.check_output(["size", str(elf)], text=True)
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            parts = lines[-1].split()
            # text + data + bss (dec column = parts[3])
            ris_sizes[role] = int(parts[3])
        except Exception:
            ris_sizes[role] = int(elf.stat().st_size)

    valid = [v for v in ris_sizes.values() if v >= 0]
    total = sum(valid) if len(valid) == 5 else -1
    return {
        "total": total,
        "kib": round(total / 1024.0, 2) if total >= 0 else -1.0,
        "gate_bytes": L1_RING_GATE_BYTES,
        "passes_gate": (0 <= total < L1_RING_GATE_BYTES),
        **ris_sizes,
    }
