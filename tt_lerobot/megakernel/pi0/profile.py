# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device dispatch profile for the pi0 persistent megakernel (aligned with ``tt_lerobot.megakernel.common``)."""

from __future__ import annotations

from ..common import resolve_dispatch_profile

NAME, DISPATCH, PE_NCOL = resolve_dispatch_profile()
PE_GRID = (PE_NCOL, 10)
