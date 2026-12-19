"""Safe safetensors loader avoiding Linux 7.0 + TT-KMD 2.9.0 MAP_PRIVATE RO-pin livelock."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
from safetensors import safe_open


def load_safetensors_anon_ram(path: str | Path) -> Dict[str, np.ndarray]:
    """Load all tensors from a safetensors file into anonymous RAM numpy arrays (float32).

    On QuietBox 2 (Linux 7.0 + TT-KMD 2.9.0), passing zero-copy ``MAP_PRIVATE`` file mmaps
    larger than 2-32 MiB to TT device upload ioctls can trigger a kernel RO-pin livelock.
    Explicitly copying into fresh anonymous RAM arrays prevents any file-backed mmap from
    reaching UMD/KMD.
    """
    result: Dict[str, np.ndarray] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for key in f.keys():
            tensor = f.get_tensor(key)
            # Detach from file-backed mmap into fresh anonymous RAM float32 buffer
            result[key] = np.array(tensor.float().numpy(), copy=True, dtype=np.float32)
    return result
