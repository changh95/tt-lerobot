"""Pytest configuration for clean CPU-only vs Tenstorrent Blackhole CI separation.

When running pure-CPU CI (``pytest -m "not tt"``), skip collecting hardware test files
that eagerly ``import ttml`` / ``import ttnn`` at module top-level so UMD is never
initialized and tests pass on CPU-only runners with zero Tenstorrent hardware.
"""

from __future__ import annotations

from pathlib import Path

_EAGER_TT_TEST_FILES = frozenset(
    {
        "test_2chip_tp_vlm_plus_sys1.py",
        "test_4chip_multi_robot_serving.py",
        "test_act_parity.py",
        "test_diffusion_parity.py",
        "test_fsdp_and_mem_eff.py",
        "test_joint_text_action_vla.py",
        "test_ops_parity.py",
        "test_phase0_smoke.py",
        "test_pi05_megakernel_live.py",
        "test_pi0_parity.py",
        "test_pi05_parity.py",
        "test_remote_policy_server.py",
        "test_smolvla_parity.py",
        "test_vla_grpo.py",
        "test_vlm_and_system2_system1.py",
    }
)


def pytest_ignore_collect(collection_path: Path, config) -> bool | None:
    markexpr = (getattr(config.option, "markexpr", None) or "").strip()
    if markexpr == "not tt" and collection_path.name in _EAGER_TT_TEST_FILES:
        return True
    return None
