"""Tile-alignment padding/unpadding helpers with full autograd support."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import ttml
import ttnn


def pad_dim_to_multiple(
    x: ttml.autograd.Tensor,
    dim: int,
    multiple: int = 32,
) -> Tuple[ttml.autograd.Tensor, int]:
    """Zero-pad ``x`` along ``dim`` up to the next multiple of ``multiple``.

    Returns ``(padded_tensor, orig_size)``. Backward automatically slices off the padded tail.
    """
    shape = list(x.shape())
    rank = len(shape)
    axis = dim if dim >= 0 else rank + dim
    orig = int(shape[axis])
    rem = orig % multiple
    if rem == 0:
        return x, orig
    pad_len = multiple - rem
    pad_shape = list(shape)
    pad_shape[axis] = pad_len
    zeros = ttml.autograd.Tensor.from_numpy(
        np.zeros(pad_shape, dtype=np.float32),
        ttnn.Layout.TILE,
        ttnn.DataType.BFLOAT16,
    )
    zeros.set_requires_grad(False)
    return ttml.ops.reshape.concat([x, zeros], axis), orig


def unpad_dim(
    x: ttml.autograd.Tensor,
    dim: int,
    orig_size: int,
) -> ttml.autograd.Tensor:
    """Slice ``x`` back to ``[0, orig_size)`` along ``dim``."""
    shape = list(x.shape())
    rank = len(shape)
    axis = dim if dim >= 0 else rank + dim
    if int(shape[axis]) == orig_size:
        return x
    return ttml.ops.reshape.slice(x, axis, 0, orig_size)
