"""Blackhole-aware ``tt-lerobot-info`` matching upstream ``lerobot-info`` output format.

Runs with **zero UMD device initialization** (inspects ``/dev/tenstorrent/*`` device nodes,
environment variables, and package metadata safely even while another process holds Blackhole chips).
"""

from __future__ import annotations

import glob
import importlib.util
import os
from importlib.metadata import PackageNotFoundError, distribution, version as metadata_version
from typing import Dict

from lerobot.scripts.lerobot_info import format_dict_for_markdown, get_sys_info


def _safe_pkg_status(pkg: str) -> str:
    try:
        return metadata_version(pkg)
    except PackageNotFoundError:
        return "Installed (source)" if importlib.util.find_spec(pkg) is not None else "N/A"


def get_tt_sys_info() -> Dict[str, str]:
    """Return upstream ``lerobot-info`` diagnostics extended with Tenstorrent Blackhole facts."""
    info = get_sys_info()

    tt_devs = [p for p in sorted(glob.glob("/dev/tenstorrent/*")) if os.path.basename(p).isdigit()]
    scripts = "N/A"
    try:
        dist = distribution("tt-lerobot")
        scripts = str(sorted(ep.name for ep in dist.entry_points if ep.group == "console_scripts"))
    except PackageNotFoundError:
        pass

    from tt_lerobot.serve.megakernel_adapter import SUPPORTED_MEGAKERNEL_POLICIES, is_megakernel_available
    from tt_lerobot.serve.tt_pi05_adapter import is_pi05_megakernel_available

    megakernel_avail = is_pi05_megakernel_available()
    avail_mk = sorted(pt for pt in SUPPORTED_MEGAKERNEL_POLICIES if is_megakernel_available(pt))
    info.update(
        {
            "tt-lerobot version": _safe_pkg_status("tt-lerobot"),
            "Tenstorrent devices (/dev/tenstorrent/*)": f"{len(tt_devs)} ({', '.join(tt_devs)})" if tt_devs else "0 (none detected)",
            "ttnn available": _safe_pkg_status("ttnn"),
            "ttml available": _safe_pkg_status("ttml"),
            "tt-pi-0.5 megakernel available": str(megakernel_avail),
            "Blackhole megakernel policies available": f"{len(avail_mk)} ({', '.join(avail_mk)})",
            "TT_METAL_HOME": os.environ.get("TT_METAL_HOME", "<unset>"),
            "TT_VISIBLE_DEVICES": os.environ.get("TT_VISIBLE_DEVICES", "<unset>"),
            "TT_MESH_GRAPH_DESC_PATH": os.environ.get("TT_MESH_GRAPH_DESC_PATH", "<unset>"),
            "tt-lerobot scripts": scripts,
        }
    )
    return info


def main() -> None:
    print(format_dict_for_markdown(get_tt_sys_info()))


if __name__ == "__main__":
    main()
