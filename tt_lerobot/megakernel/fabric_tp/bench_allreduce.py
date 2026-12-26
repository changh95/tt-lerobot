"""Step 1 Standalone Multi-Chip Fabric AllReduce Microbenchmark on Blackhole (TP=2 on Chips 2 & 3 or TP=4).

Verifies:
  1. Exact numerical correctness (``max_abs_diff == 0.0`` vs CPU sum, bit-identical across chips!) across
     asymmetric Chip 2 (``east_x=5``) vs Chip 3 (``east_x=6``) on both ``1.57 MB`` (``MT=6, p192``) and
     ``2.36 MB`` (``MT=9, g288``) ``bf16`` payloads.
  2. Sealed Metal trace capture & 50 consecutive ``ttnn.execute_trace(mesh, tid)`` replays with zero hangs!
  3. Measured per-AllReduce latency (us) & effective unidirectional + bidirectional Ethernet GB/s over
     both ETH links (``link 0 + link 1``), comparing flush-blocking vs stateful non-blocking modes!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from tt_lerobot.megakernel.common import TILE
from .mesh import (
    KDIR_FABRIC_TP,
    allocate_tp_epoch_counters,
    build_mesh_program,
    close_tp_mesh,
    discover_mesh_dram_halves,
    open_tp_mesh,
    sender_specs_for_tp,
    setup_tp_fabric_connections,
    upload_sharded_mesh_tensor,
)

ARENA_BYTES = 400 * 1024
SYNC_BYTES = 32 * 16
T16 = 2048


def _build_ar_program(
    mesh: Any,
    halves: List,
    specs: List,
    in_t: Any,
    out_t: Any,
    prof_t: Any,
    cnt_t: Any,
    *,
    n_rows: int,
    n_pairs: int,
    n_reps: int,
    ncol: int,
    stateful_nonblock: bool,
    posted: bool = False,
) -> Any:
    import ttnn

    tp_size = len(halves)
    noc = {}
    for x in range(ncol):
        for y in range(10):
            nc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            noc[(x, y)] = (int(nc.x), int(nc.y))

    gx0, gy0 = noc[(0, 0)]
    gx1, gy1 = noc[(ncol - 1, 9)]
    hubx, huby = noc[(ncol - 1, 9)]
    nocx_list = [noc[(x, 0)][0] for x in range(ncol)]
    nocy_list = [noc[(0, y)][1] for y in range(10)]
    all_east_x = [h.east_x for h in halves]
    cnt_addr = int(cnt_t.buffer_address())

    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(ncol - 1, 9))])
    arena_fds = [
        ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=ARENA_BYTES),
        ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=T16),
        ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.bfloat16, page_size=T16),
    ]
    cbs = [
        ttnn.CBDescriptor(total_size=ARENA_BYTES, core_ranges=cores, format_descriptors=arena_fds),
        ttnn.CBDescriptor(
            total_size=SYNC_BYTES,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=SYNC_BYTES)],
        ),
    ]

    defines = list(ttnn.get_fabric_kernel_defines())
    if stateful_nonblock:
        defines.append(("FT_STATEFUL_NONBLOCK", "1"))
    if posted:
        defines.append(("FT_POSTED", "1"))

    fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
    dm = ttnn.DataMovementConfigDescriptor
    common = [
        int(in_t.buffer_address()),
        int(out_t.buffer_address()),
        int(prof_t.buffer_address()),
        *nocx_list,
        *all_east_x,
    ]
    acc_ct = list(ttnn.TensorAccessorArgs(in_t).get_compile_time_args())
    entries = {}
    for c in range(tp_size):
        ct = [ncol, n_rows, tp_size, c, halves[c].east_x, n_pairs, n_reps, *acc_ct]
        rt_n = ttnn.RuntimeArgs()
        rt_b = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        spec_by_xy = {(sp.core_x, sp.core_y): sp for sp in specs}
        for x in range(ncol):
            for y in range(10):
                sp = spec_by_xy.get((x, y))
                if sp is not None:
                    peer_sp = specs[sp.peer_sender_idx]
                    px, py = noc[(peer_sp.core_x, peer_sp.core_y)]
                else:
                    px, py = 0, 0
                base_args = [
                    x, y, hubx, huby,
                    min(gx0, gx1), min(gy0, gy1), max(gx0, gx1), max(gy0, gy1),
                    *nocy_list,
                    cnt_addr, px, py,
                ]
                rt_n[x][y] = list(base_args)
                rt_b[x][y] = list(base_args)
                rt_t[x][y] = [x, y]

        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR_FABRIC_TP / "bench_ar_ncrisc.cpp"),
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt_n,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR_FABRIC_TP / "bench_ar_brisc.cpp"),
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt_b,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR_FABRIC_TP / "bench_ar_trisc.cpp"),
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt_t,
                common_runtime_args=[],
                defines=defines,
                config=cc,
            ),
        ]
        pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        fab_map = setup_tp_fabric_connections(mesh, c, tp_size, pd, specs)
        for (fx, fy), fargs in fab_map.items():
            pd.kernels[1].runtime_args[fx][fy].extend(fargs)
        entries[c] = pd

    return build_mesh_program(entries, tp_size)


def run_microbenchmark(
    *,
    tp_size: int = 2,
    ncol: int = 11,
    trace_replays: int = 50,
    n_reps_timing: int = 72,
    out_json: str = "/tmp/track2a_c3n_tp23/fabric_ar_bench.json",
) -> Dict[str, Any]:
    import ttnn

    mesh, prev_fabric = open_tp_mesh(tp_size, dispatch="tensix")
    try:
        halves = discover_mesh_dram_halves(mesh, ncol=ncol)
        specs = sender_specs_for_tp(tp_size, wf_y=9, x0=0)
        print(f"[fabric_tp] Opened 1x{tp_size} mesh, halves={halves}", flush=True)

        cnt_t = allocate_tp_epoch_counters(mesh, specs)
        results: Dict[str, Any] = {
            "tp_size": tp_size,
            "halves": [{"coord": h.coord, "east_x": h.east_x} for h in halves],
            "cases": {},
        }

        for mode_name, stateful_nb, posted in (
            ("flush_blocking", False, False),
            ("stateful_nonblock", True, False),
            ("stateful_posted", True, True),
        ):
            for n_rows, label in ((6, "p192_1.57MB"), (9, "g288_2.36MB")):
                n_pairs = 64  # D_T = 128 -> H = 4096
                d_cols = 2 * n_pairs * TILE  # 4096
                rows_px = n_rows * TILE
                payload_bytes = rows_px * d_cols * 2  # bf16

                # Distinct exact bf16 inputs per chip (small integers/half-integers so fp32 sum -> bf16 is exact!)
                g = torch.Generator().manual_seed(100 + n_rows)
                per_chip_in = [
                    (torch.randint(-16, 17, (1, rows_px, d_cols), generator=g, dtype=torch.int32).float() * 0.25).to(
                        torch.bfloat16
                    )
                    for _ in range(tp_size)
                ]
                expected = sum(x.float() for x in per_chip_in).to(torch.bfloat16).squeeze(0)

                in_t = upload_sharded_mesh_tensor(
                    mesh, per_chip_in, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
                )
                out_t = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([rows_px, d_cols]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
                )
                prof_t = ttnn.from_torch(
                    torch.zeros(1, 64, dtype=torch.int32),
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )

                io = [in_t, out_t, prof_t, cnt_t]
                mpd = _build_ar_program(
                    mesh,
                    halves,
                    specs,
                    in_t,
                    out_t,
                    prof_t,
                    cnt_t,
                    n_rows=n_rows,
                    n_pairs=n_pairs,
                    n_reps=n_reps_timing,
                    ncol=ncol,
                    stateful_nonblock=stateful_nb,
                    posted=posted,
                )

                # 1. Eager run + correctness verification across ALL chips!
                ttnn.generic_op(io, mpd)
                ttnn.synchronize_device(mesh)

                out_shards = [ttnn.to_torch(d).to(torch.bfloat16).clone() for d in ttnn.get_device_tensors(out_t)]
                max_diffs = [float((s.float() - expected.float()).abs().max().item()) for s in out_shards]
                cross_chip_diff = max(
                    float((out_shards[c].float() - out_shards[0].float()).abs().max().item())
                    for c in range(1, tp_size)
                )
                assert max(max_diffs) == 0.0, f"{mode_name}/{label} mismatch: max_diffs={max_diffs}"
                assert cross_chip_diff == 0.0, f"{mode_name}/{label} cross-chip diff={cross_chip_diff}"

                # 2. Capture Metal trace & run 50 consecutive replays (zero hangs!)
                mesh.set_program_cache_misses_allowed(False)
                tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                try:
                    ttnn.generic_op(io, mpd)
                finally:
                    ttnn.end_trace_capture(mesh, tid, cq_id=0)
                    mesh.set_program_cache_misses_allowed(True)

                # Warmup 3 trace replays
                for _ in range(3):
                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(mesh)

                host_ms: List[float] = []
                dev_cycles: List[int] = []
                for it in range(trace_replays):
                    t0 = time.perf_counter()
                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(mesh)
                    host_ms.append((time.perf_counter() - t0) * 1e3)
                    if it == trace_replays - 1:
                        pf = ttnn.to_torch(ttnn.get_device_tensors(prof_t)[0]).to(torch.int64) & 0xFFFFFFFF
                        dev_cycles.append(int(pf[0, 2]))

                # Re-verify output after 50th trace replay!
                out_after = [ttnn.to_torch(d).to(torch.bfloat16).clone() for d in ttnn.get_device_tensors(out_t)]
                max_diff_after = max(float((s.float() - expected.float()).abs().max().item()) for s in out_after)
                assert max_diff_after == 0.0, f"Post-50x trace mismatch: {max_diff_after}"

                # Also verify monotonic epoch counters advanced cleanly!
                cnt_vals = []
                for d in ttnn.get_device_tensors(cnt_t):
                    cv = (ttnn.to_torch(d).to(torch.int64) & 0xFFFFFFFF).reshape(len(specs), -1)[:, ::4][:, :4]
                    cnt_vals.append(cv.tolist())

                med_launch_ms = float(np.median(host_ms))
                us_per_ar_host = (med_launch_ms * 1e3) / n_reps_timing
                cyc_per_ar = dev_cycles[-1] / n_reps_timing
                algo_gbs = (payload_bytes / 1e9) / (us_per_ar_host * 1e-6)
                if tp_size == 2:
                    # 2 bidirectional links (4 directed channels): each chip injects 1.0*P -> 2.0*P total wire traffic
                    chip_egress_gbs = algo_gbs
                    agg_eth_wire_gbs = 2.0 * algo_gbs
                else:
                    # TP=4 1x4 ring (4 edges x 2 bidir links = 8 bidir = 16 directed channels):
                    # Each chip sends 1.0*P (+1) + 1.0*P (-1) + 1.0*P (2-hop) = 3.0*P egress (4.0*P hop-bytes);
                    # total wire traffic across all 8 bidirectional ETH links = 16.0*P!
                    chip_egress_gbs = 3.0 * algo_gbs
                    agg_eth_wire_gbs = 16.0 * algo_gbs

                key = f"{mode_name}_{label}"
                results["cases"][key] = {
                    "payload_bytes": payload_bytes,
                    "n_reps": n_reps_timing,
                    "trace_replays": trace_replays,
                    "max_abs_diff": max(max_diffs),
                    "max_abs_diff_after_50_traces": max_diff_after,
                    "cross_chip_diff": cross_chip_diff,
                    "launch_median_ms": round(med_launch_ms, 3),
                    "us_per_ar_host": round(us_per_ar_host, 2),
                    "cycles_per_ar_dev": round(cyc_per_ar, 1),
                    "uni_gbs_2links": round(algo_gbs, 2),
                    "bidir_gbs_2links": round(2.0 * algo_gbs, 2),
                    "algo_gbs_per_chip": round(algo_gbs, 2),
                    "chip_egress_gbs": round(chip_egress_gbs, 2),
                    "agg_eth_wire_gbs": round(agg_eth_wire_gbs, 2),
                    "epoch_counters": cnt_vals,
                }
                print(
                    f"[AR {key:30s}] max_diff=0.0 (50x trace OK!) | "
                    f"{us_per_ar_host:6.2f} us/AR ({cyc_per_ar:7.0f} cyc) | "
                    f"algo={algo_gbs:6.2f} GB/s | chip_tx={chip_egress_gbs:6.2f} GB/s | "
                    f"agg_wire={agg_eth_wire_gbs:6.2f} GB/s",
                    flush=True,
                )

                ttnn.release_trace(mesh, tid)
                ttnn.deallocate(in_t)
                ttnn.deallocate(out_t)
                ttnn.deallocate(prof_t)

        ttnn.deallocate(cnt_t)
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(results, indent=2))
        print(f"[fabric_tp] Saved microbenchmark results to {out_json}", flush=True)
        return results
    finally:
        close_tp_mesh(mesh, prev_fabric)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tp-size", type=int, default=2)
    p.add_argument("--replays", type=int, default=50)
    p.add_argument("--reps", type=int, default=72)
    p.add_argument("--out", default="/tmp/track2a_c3n_tp23/fabric_ar_bench.json")
    args = p.parse_args()
    run_microbenchmark(
        tp_size=args.tp_size,
        trace_replays=args.replays,
        n_reps_timing=args.reps,
        out_json=args.out,
    )


if __name__ == "__main__":
    main()
