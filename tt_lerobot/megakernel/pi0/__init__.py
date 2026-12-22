# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Modular persistent Blackhole megakernel for Pi-0 (3 persistent ``ttnn.generic_op`` programs + Metal trace)."""

from .model import PI0Megakernel, PI0Preprocessor
from .pe_program import kernel_digest

__all__ = ["PI0Megakernel", "PI0Preprocessor", "kernel_digest"]
