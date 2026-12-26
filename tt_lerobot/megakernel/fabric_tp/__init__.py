"""Reusable Blackhole Multi-Chip Persistent Megakernel Fabric TP Library (``TP=2`` ``1x2`` & ``TP=4`` ``1x4``).

Strictly zero-UMD at import time: importing this package never imports ``ttnn``.
"""

from __future__ import annotations

from .mesh import (
    DramHalves,
    MeshPersistentBufferRegistry,
    SenderSpec,
    allocate_tp_epoch_counters,
    build_mesh_program,
    check_mesh_elf_ring,
    close_tp_mesh,
    core_range,
    discover_mesh_dram_halves,
    fabric_node_id,
    noop_program,
    open_tp_mesh,
    pinned_threads,
    relax_dispatch_affinity,
    sender_specs_for_tp,
    setup_tp_fabric_connections,
    split_we,
    upload_replicated_mesh_tensor,
    upload_sharded_bank_striped_arena,
    upload_sharded_mesh_tensor,
    verify_mesh_fabric_links,
)

__all__ = [
    "DramHalves",
    "MeshPersistentBufferRegistry",
    "SenderSpec",
    "allocate_tp_epoch_counters",
    "build_mesh_program",
    "check_mesh_elf_ring",
    "close_tp_mesh",
    "core_range",
    "discover_mesh_dram_halves",
    "fabric_node_id",
    "noop_program",
    "open_tp_mesh",
    "pinned_threads",
    "relax_dispatch_affinity",
    "sender_specs_for_tp",
    "setup_tp_fabric_connections",
    "split_we",
    "upload_replicated_mesh_tensor",
    "upload_sharded_bank_striped_arena",
    "upload_sharded_mesh_tensor",
    "verify_mesh_fabric_links",
]
